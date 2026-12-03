"""Minimal-Substitution Dynamic Unit Tokenizer (Phase #1, docs/designs/minimal_substitution_tokenizer_plan.md).

Principle (user-approved A1 + A2):
- A linguistic unit is the minimal span substitutable by another unit in the same context frame.
- Cuts cleanly down to stem + inflectional ending (`あま | い`, `walk | ed`) across productive paradigms,
  keeps indivisible roots (`りんご`, `にわとり`, `red`, `apple`, `sweet`) intact, and strictly forbids
  gluing across productive boundary particles (`コアラ | は | あま | い`, never `はあまい`).
- Preserves 100% lossless UTF-8 reversibility (`decode(encode(s)) == s`) via base raw byte IDs 4..259.
- Supports online dynamic sprouting of unseen words as new immutable tail IDs, surfacing frame neighbors
  for compositional embedding initialization and ProtoMindCore concept comparison.
- Strictly language-agnostic: zero hardcoded characters, scripts, particles, or suffixes.
"""

from __future__ import annotations

import json
import math
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from models.branching_units import GrowingUnitTree
from models.unit_tokenizer import (
    _SPECIAL_RE,
    PAD_TOKEN,
    UNIT_SPECIAL_TOKENS,
    _format_tok_str,
    _iter_chunks,
)

_BOS_FRAME = "<BOS>"
_EOS_FRAME = "<EOS>"


def _entropy_from_counts(counts: Counter[str] | dict[str, int]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return -sum((c / tot) * math.log(c / tot) for c in counts.values() if c > 0)


def _is_pure_content(s: str) -> bool:
    if not s:
        return False
    return all(not ch.isspace() and not unicodedata.category(ch).startswith("P") for ch in s)


class MinimalSubstitutionTokenizer:
    """Lossless, boundary-protected unigram tokenizer with paradigmatic minimal substitution & online sprouting."""

    def __init__(
        self,
        pieces: list[str] | None = None,
        piece_logp: list[float] | None = None,
        *,
        special_tokens: list[str] | None = None,
        boundary_units: list[str] | None = None,
        paradigm_suffixes: list[str] | None = None,
        alternating_stems: Iterable[str] | None = None,
        outer_clitics: Iterable[str] | None = None,
        frame_fillers: dict[str, list[str]] | None = None,
    ) -> None:
        self.special_tokens: list[str] = list(special_tokens or UNIT_SPECIAL_TOKENS)
        self.n_special = len(self.special_tokens)
        self.byte_offset = self.n_special

        self.pieces: list[str] = list(pieces or [])
        self.piece_logp: list[float] = (
            list(piece_logp)
            if piece_logp is not None and len(piece_logp) == len(self.pieces)
            else [-10.0 for _ in self.pieces]
        )

        self.boundary_units: list[str] = list(boundary_units or [])
        self.boundary_set: set[str] = set(self.boundary_units)
        self.paradigm_suffixes: list[str] = list(paradigm_suffixes or [])
        self.paradigm_suffix_set: set[str] = set(self.paradigm_suffixes)
        self.alternating_stems: list[str] = list(alternating_stems or [])
        self._alt_stem_set: set[str] = set(self.alternating_stems)
        self.outer_clitics: list[str] = list(outer_clitics or [])
        self.outer_clitic_set: set[str] = set(self.outer_clitics)
        self._inner_para_set: set[str] = self.paradigm_suffix_set - self.outer_clitic_set
        self.frame_fillers: dict[str, list[str]] = {
            str(k): list(v) for k, v in (frame_fillers or {}).items()
        }

        self.token_bytes: list[bytes] = []
        self.itos: list[str] = []
        self.stoi: dict[str, int] = {}
        self.special_to_id: dict[str, int] = {}
        self._piece_to_id: dict[str, int] = {}
        self._id_to_logp: dict[int, float] = {}
        self._max_piece_len = 1
        self._max_para_len = 0
        self._alt_stem_tid: dict[str, int] = {}
        self._max_alt_len = 0
        self._chunk_cache: dict[str, list[int]] = {}
        self._pending_sprout: Counter[str] = Counter()
        self._unit_to_frames: dict[str, list[str]] = defaultdict(list)

        self._rebuild_tables()

    def _rebuild_tables(self) -> None:
        self.token_bytes = []
        self.itos = []
        self.stoi = {}
        self._piece_to_id = {}
        self._id_to_logp = {}
        self._max_piece_len = 1

        for sp in self.special_tokens:
            self.token_bytes.append(b"")
            self.itos.append(sp)
        for b in range(256):
            raw = bytes([b])
            self.token_bytes.append(raw)
            self.itos.append(_format_tok_str(raw))
            self._id_to_logp[self.byte_offset + b] = -24.0
            if b < 0x80:
                s = raw.decode("utf-8")
                self._piece_to_id[s] = self.byte_offset + b

        for p_str, lp in zip(self.pieces, self.piece_logp):
            raw_b = p_str.encode("utf-8")
            idx = len(self.token_bytes)
            self.token_bytes.append(raw_b)
            self.itos.append("\\n" if p_str == "\n" else p_str)
            self._piece_to_id[p_str] = idx
            self._id_to_logp[idx] = float(lp)
            if len(p_str) > self._max_piece_len:
                self._max_piece_len = len(p_str)

        for idx, s in enumerate(self.itos):
            if s not in self.stoi or idx >= self.byte_offset + 256:
                self.stoi[s] = idx
        if "\n" in self._piece_to_id:
            self.stoi["\n"] = self._piece_to_id["\n"]
            self.stoi["\\n"] = self._piece_to_id["\n"]
        self.special_to_id = {sp: i for i, sp in enumerate(self.special_tokens)}
        for sp, i in self.special_to_id.items():
            self.stoi[sp] = i

        self._unit_to_frames = defaultdict(list)
        self._inner_para_set = self.paradigm_suffix_set - self.outer_clitic_set
        self._max_para_len = max((len(p) for p in self._inner_para_set), default=0)
        self._alt_stem_tid = {
            st: self._piece_to_id[st] for st in self._alt_stem_set if st in self._piece_to_id
        }
        self._max_alt_len = max((len(st) for st in self._alt_stem_tid), default=0)
        for fk, fillers in self.frame_fillers.items():
            for fl in fillers:
                self._unit_to_frames[fl].append(fk)
        self._chunk_cache.clear()

    def __len__(self) -> int:
        return len(self.token_bytes)

    def _default_sprout_logp(self) -> float:
        multi_lps = [
            lp for p, lp in zip(self.pieces, self.piece_logp) if len(p) >= 2
        ]
        if not multi_lps:
            return -6.0
        return float(statistics.median(multi_lps))

    # ------------------------------------------------------------------
    # Unsupervised Minimal-Substitution Discovery
    # ------------------------------------------------------------------

    @staticmethod
    def _discover_boundaries_and_paradigms(
        chunk_freq: Counter[str],
        *,
        tree: GrowingUnitTree | None = None,
        min_freq: int = 2,
        max_entropy_chunks: int = 60_000,
    ) -> tuple[list[str], list[str], set[str], set[str], dict[str, list[str]]]:
        """Discover bilateral boundary units, inflectional paradigms, and alternating stems."""
        top_chunks = chunk_freq.most_common(max_entropy_chunks)
        n_types = max(1, len(chunk_freq))

        # 1. Apriori substring counts (len 1..6) and 1-char (+ 2-char right lookahead) neighbor counters
        sub_freq: Counter[str] = Counter()
        left_nbr: dict[str, Counter[str]] = defaultdict(Counter)
        right_nbr: dict[str, Counter[str]] = defaultdict(Counter)
        right2_nbr: dict[str, Counter[str]] = defaultdict(Counter)
        char_start_cnt: Counter[str] = Counter()
        char_mid_cnt: Counter[str] = Counter()
        char_end_cnt: Counter[str] = Counter()
        char_tot_cnt: Counter[str] = Counter()

        # Use type-level weighting when corpus is small so repeated templates don't skew char entropy
        use_type_ent = n_types < 1000
        for ch_str, fr in top_chunks:
            w_ent = 1 if use_type_ent else fr
            L = len(ch_str)
            for i, ch in enumerate(ch_str):
                char_tot_cnt[ch] += fr
                if L == 1:
                    char_start_cnt[ch] += fr
                    char_end_cnt[ch] += fr
                elif i == 0:
                    char_start_cnt[ch] += fr
                elif i == L - 1:
                    char_end_cnt[ch] += fr
                else:
                    char_mid_cnt[ch] += fr
                lc = "<BOC>" if i == 0 else ch_str[i - 1]
                rc = "<EOC>" if i + 1 == L else ch_str[i + 1]
                rc2 = "<EOC>" if i + 1 == L else ch_str[i + 1 : min(L, i + 3)]
                left_nbr[ch][lc] += w_ent
                right_nbr[ch][rc] += w_ent
                right2_nbr[ch][rc2] += w_ent
                sub_freq[ch] += fr

        # Grow lengths 2..6 with Apriori filter on immediate prefix & suffix
        min_sub_f = max(min_freq, len(top_chunks) // 15000)
        for length in range(2, 7):
            cand_len: Counter[str] = Counter()
            for ch_str, fr in top_chunks:
                n_c = len(ch_str)
                if n_c < length:
                    continue
                for i in range(n_c - length + 1):
                    s = ch_str[i : i + length]
                    if sub_freq.get(s[:-1], 0) >= min_sub_f and sub_freq.get(s[1:], 0) >= min_sub_f:
                        cand_len[s] += fr
            surviving = {s for s, f in cand_len.items() if f >= min_sub_f}
            if not surviving:
                break
            sub_freq.update({s: cand_len[s] for s in surviving})
            if length <= 4:
                for ch_str, fr in top_chunks:
                    w_ent = 1 if use_type_ent else fr
                    n_c = len(ch_str)
                    if n_c < length:
                        continue
                    for i in range(n_c - length + 1):
                        s = ch_str[i : i + length]
                        if s not in surviving:
                            continue
                        lc = "<BOC>" if i == 0 else ch_str[i - 1]
                        rc = "<EOC>" if i + length == n_c else ch_str[i + length]
                        left_nbr[s][lc] += w_ent
                        right_nbr[s][rc] += w_ent

        h_left: dict[str, float] = {s: _entropy_from_counts(c) for s, c in left_nbr.items()}
        h_right: dict[str, float] = {s: _entropy_from_counts(c) for s, c in right_nbr.items()}
        h_right2: dict[str, float] = {
            s: max(h_right.get(s, 0.0), 0.85 * _entropy_from_counts(c)) for s, c in right2_nbr.items()
        }

        # 2. Bilateral boundary units (B_conn) with independent-side & slot-substitution verification
        scale_n = max(5, min(n_types, len(char_tot_cnt)))
        h_conn = max(0.65, min(1.80, 0.42 * math.log(scale_n)))
        h_side = max(0.50, min(1.15, 0.28 * math.log(scale_n)))

        raw_b_cands = [
            ch
            for ch, tot in char_tot_cnt.items()
            if tot >= max(min_freq * 2, len(top_chunks) // 2500)
            and unicodedata.category(ch).startswith("L")
            and h_left.get(ch, 0.0) >= 0.85 * h_conn
            and h_right2.get(ch, 0.0) >= 0.60 * h_conn
            and (char_mid_cnt[ch] / max(1, tot)) >= 0.35
        ]
        tree_phi_bonus_set = (
            {u for u in tree.phi_right if len(u) == 1 and _is_pure_content(u)}
            if tree is not None
            else set()
        )

        # Track distinct left-stems (and distinct final chars of L) reaching `u + R[:3]`
        u_rprefix_lefts: dict[tuple[str, str], set[str]] = defaultdict(set)
        u_rprefix_lastchars: dict[tuple[str, str], set[str]] = defaultdict(set)
        b_cand_set = set(raw_b_cands)
        if b_cand_set:
            for ch_str, _ in top_chunks[:35_000]:
                n_c = len(ch_str)
                if n_c < 5:
                    continue
                for i in range(2, n_c - 2):
                    u = ch_str[i]
                    if u in b_cand_set:
                        key = (u, ch_str[i + 1 : min(n_c, i + 4)])
                        u_rprefix_lefts[key].add(ch_str[:i])
                        u_rprefix_lastchars[key].add(ch_str[i - 1])

        def _is_right_free_after_u(u: str, seg_r: str) -> bool:
            if len(seg_r) < 2:
                return False
            r_probe = seg_r[: min(4, len(seg_r))]
            r_probe2 = seg_r[: min(2, len(seg_r))]
            r_prefix3 = seg_r[: min(3, len(seg_r))]
            return (
                seg_r in chunk_freq
                or "<BOC>" in left_nbr.get(r_probe, {})
                or "<BOC>" in left_nbr.get(r_probe2, {})
                or h_left.get(r_probe, 0.0) >= h_side
                or h_left.get(r_probe2, 0.0) >= h_side
                or (
                    len(seg_r) >= 3
                    and len(u_rprefix_lefts.get((u, r_prefix3), ())) >= 2
                    and len(u_rprefix_lastchars.get((u, r_prefix3), ())) >= 2
                )
            )

        indep_num: Counter[str] = Counter()
        indep_den: Counter[str] = Counter()
        left_stems_of_u: dict[str, set[str]] = defaultdict(set)
        if b_cand_set:
            for ch_str, fr in top_chunks[:35_000]:
                n_c = len(ch_str)
                if n_c < 4:
                    continue
                for i in range(1, n_c - 1):
                    u = ch_str[i]
                    if u not in b_cand_set:
                        continue
                    indep_den[u] += fr
                    left_part = ch_str[:i]
                    if len(left_part) < 2:
                        continue
                    right_part = ch_str[i + 1 :]
                    l_probe = left_part[-min(4, len(left_part)) :]
                    l_ok = (left_part in chunk_freq) or (h_right.get(l_probe, 0.0) >= h_side)
                    r_ok = _is_right_free_after_u(u, right_part)
                    if l_ok and r_ok:
                        indep_num[u] += fr
                        left_stems_of_u[u].add(left_part)

        strong_anchors = {
            u
            for u in b_cand_set
            if indep_den.get(u, 0) > 0
            and h_left.get(u, 0.0) >= 0.85 * h_conn
            and (
                ((indep_num[u] / indep_den[u]) >= 0.18 and h_right2.get(u, 0.0) >= 0.85 * h_conn)
                or ((indep_num[u] / indep_den[u]) >= 0.60 and h_right2.get(u, 0.0) >= 0.60 * h_conn)
            )
        }

        boundary_scores: list[tuple[float, str]] = []
        min_shared_b_stems = max(2, min(6, len(strong_anchors) + 1))
        large_b_corpus = n_types >= 1000
        min_slot_rate = 0.25 if large_b_corpus else 0.15
        for u in b_cand_set:
            den = indep_den.get(u, 0)
            if den <= 0:
                continue
            rate = indep_num[u] / den
            is_bilateral = (u in strong_anchors)
            shares_anchor_slot = (
                rate >= min_slot_rate
                and h_left.get(u, 0.0) >= 0.85 * h_conn
                and any(len(left_stems_of_u[u] & left_stems_of_u[a]) >= min_shared_b_stems for a in strong_anchors)
            )
            if is_bilateral or shares_anchor_slot:
                bonus = 1.15 if u in tree_phi_bonus_set else 1.0
                score = rate * math.sqrt(max(1e-6, h_left.get(u, 0.0) * h_right2.get(u, 0.0))) * math.log1p(den) * bonus
                boundary_scores.append((score, u))
        boundary_scores.sort(reverse=True)
        # Keep genuine high-frequency clause connectors via relative distributional cliff
        if boundary_scores:
            top_score = boundary_scores[0][0]
            top_den = max(indep_den[u] for _, u in boundary_scores)
            min_b_den = max(min_freq * 2, int(0.05 * top_den))
            b_cap = 10 if large_b_corpus else 12
            boundary_units = [
                u
                for sc, u in boundary_scores
                if sc >= 0.24 * top_score and indep_den[u] >= min_b_den
            ][:b_cap]
        else:
            boundary_units = []
        boundary_set = set(boundary_units)

        # Track 1-char stems that freely take multiple boundary units at >= 20% of chunk-initial occurrences
        short_free_lefts: set[str] = set()
        if boundary_set:
            short_l_b: dict[str, set[str]] = defaultdict(set)
            short_l_b_fr: Counter[str] = Counter()
            short_l_tot: Counter[str] = Counter()
            for ch_str, fr in top_chunks:
                if len(ch_str) >= 2:
                    c0 = ch_str[0]
                    short_l_tot[c0] += fr
                    if c0 not in boundary_set and ch_str[1] in boundary_set:
                        short_l_b[c0].add(ch_str[1])
                        short_l_b_fr[c0] += fr
            req_b = 2 if n_types < 300 else 4
            for lc, bset in short_l_b.items():
                if (
                    len(bset) >= req_b
                    and (short_l_b_fr[lc] / max(1, short_l_tot[lc])) >= 0.20
                    and h_right.get(lc, 0.0) >= h_side
                ):
                    short_free_lefts.add(lc)

        # Track multi-char stems appearing directly before >= 2 distinct boundary units
        left_b_sets: dict[str, set[str]] = defaultdict(set)
        if boundary_set:
            for ch_str, _ in top_chunks:
                n_c = len(ch_str)
                if n_c < 3:
                    continue
                for i in range(2, n_c):
                    if ch_str[i] in boundary_set:
                        left_b_sets[ch_str[:i]].add(ch_str[i])

        # Helper to split one chunk cleanly at bilateral B_conn boundaries
        def _split_chunk_at_boundaries(chunk: str) -> list[str]:
            if not boundary_set or len(chunk) < 2:
                return [chunk]
            out: list[str] = []
            prev = 0
            n_c = len(chunk)
            i = 0
            while i < n_c:
                ch = chunk[i]
                if ch in boundary_set and i > prev:
                    left_span = chunk[prev:i]
                    rem = chunk[i + 1 :]
                    l_probe = left_span[-min(4, len(left_span)) :]
                    left_indep = (
                        len(left_span) >= 2
                        and (
                            left_span in chunk_freq
                            or len(left_b_sets.get(left_span, ())) >= 2
                            or h_right.get(l_probe, 0.0) >= h_side
                        )
                    )
                    # Defer split on doubled boundary char ONLY when left_span is not independently free
                    if rem and rem[0] == ch and not left_indep:
                        i += 1
                        continue
                    left_plus_ch = left_span + ch
                    l_cf = chunk_freq.get(left_span, 0)
                    lpc_cf = chunk_freq.get(left_plus_ch, 0)
                    is_lexical_root_ending_in_b = (
                        len(left_span) >= 2
                        and lpc_cf >= max(min_freq * 2, 4)
                        and lpc_cf > l_cf * 2
                        and (
                            not rem
                            or rem[0] in boundary_set
                            or len(left_b_sets.get(left_plus_ch, ())) >= 3
                        )
                    )
                    if is_lexical_root_ending_in_b:
                        i += 1
                        continue
                    if not rem:
                        l_free = (
                            (len(left_span) >= 2 and (l_cf >= min_freq or len(left_b_sets.get(left_span, ())) >= 2))
                            or (len(left_span) == 1 and (left_span in short_free_lefts or left_span in boundary_set))
                        )
                        r_free = True
                    else:
                        nxt_b = len(rem)
                        for k in range(1, len(rem)):
                            if rem[k] in boundary_set:
                                nxt_b = k
                                break
                        seg_r = rem[:nxt_b]
                        r_free = _is_right_free_after_u(ch, seg_r) or (
                            len(seg_r) == 1 and nxt_b < len(rem) and seg_r in short_free_lefts
                        )
                        if len(seg_r) == 1 and not r_free and nxt_b + 1 < len(rem):
                            nxt_b2 = len(rem)
                            for k in range(nxt_b + 1, len(rem)):
                                if rem[k] in boundary_set:
                                    nxt_b2 = k
                                    break
                            r_free = _is_right_free_after_u(ch, rem[:nxt_b2])
                        is_fixed_idiom = (
                            chunk_freq[chunk] >= max(min_freq * 4, 8)
                            and left_span not in chunk_freq
                            and h_right.get(l_probe, 0.0) == 0.0
                            and len(left_b_sets.get(left_span, ())) <= 1
                        )
                        lp_probe = left_plus_ch[-min(4, len(left_plus_ch)) :]
                        is_stem_internal = (
                            left_span not in chunk_freq
                            and h_right.get(l_probe, 0.0) == 0.0
                            and len(left_b_sets.get(left_span, ())) <= 1
                            and (
                                left_plus_ch in chunk_freq
                                or h_right.get(lp_probe, 0.0) >= h_side
                                or len(left_b_sets.get(left_plus_ch, ())) >= 2
                            )
                        )
                        l_free = (
                            (
                                len(left_span) >= 2
                                and (
                                    l_cf >= min_freq
                                    or h_right.get(l_probe, 0.0) >= h_side
                                    or (ch in strong_anchors and r_free and not is_fixed_idiom and not is_stem_internal)
                                )
                            )
                            or (len(left_span) == 1 and (left_span in short_free_lefts or left_span in boundary_set))
                        )
                    if not (l_free and r_free):
                        i += 1
                        continue
                    out.append(left_span)
                    out.append(ch)
                    prev = i + 1
                i += 1
            if prev < n_c:
                out.append(chunk[prev:])
            return out or [chunk]

        # 3. Pre-split chunks at B_conn and discover productive inflectional paradigms (S_inf)
        span_freq: Counter[str] = Counter()
        chunk_to_bspans: dict[str, list[str]] = {}
        for ch_str, fr in chunk_freq.items():
            bs = _split_chunk_at_boundaries(ch_str)
            chunk_to_bspans[ch_str] = bs
            for s in bs:
                if s not in boundary_set:
                    span_freq[s] += fr

        # Collect (stem, ending) for purely-letter spans (`stem_len >= 2`, `ending_len` in `0..4`)
        stem_endings: dict[str, Counter[str]] = defaultdict(Counter)
        ending_all_stems: dict[str, set[str]] = defaultdict(set)
        for sp, fr in span_freq.items():
            if len(sp) < 2 or not all(unicodedata.category(ch).startswith("L") for ch in sp):
                continue
            stem_endings[sp][""] += fr
            for elen in range(1, min(5, len(sp) - 1)):
                stem = sp[:-elen]
                end = sp[-elen:]
                if len(stem) >= 2:
                    stem_endings[stem][end] += fr
                    ending_all_stems[end].add(stem)

        # Enforce branching-point purity (< 0.85 single-first-char dominance) so partial stems (`wa`, `wal`, `あたた`) never fracture roots
        stem_total_mass: dict[str, int] = {st: sum(ec.values()) for st, ec in stem_endings.items()}
        multi_ending_stems: dict[str, set[str]] = {}
        for st, ec in stem_endings.items():
            if len(ec) < 2:
                continue
            tot_m = stem_total_mass[st]
            first_c_counts: Counter[str] = Counter()
            for e, c in ec.items():
                first_c_counts[e[0] if e else "<EOC>"] += c
            if (first_c_counts.most_common(1)[0][1] / max(1, tot_m)) >= 0.85:
                continue
            valid_ends = {
                e for e, c in ec.items() if c >= max(1, int(0.025 * tot_m))
            }
            if len(valid_ends) >= 2:
                multi_ending_stems[st] = valid_ends

        ending_alt_stems: dict[str, set[str]] = defaultdict(set)
        for st, vends in multi_ending_stems.items():
            for e in vends:
                if e:
                    ending_alt_stems[e].add(st)

        min_stems_inf = max(2, min(14, len(span_freq) // 250))
        tree_phi_r = (
            {
                u
                for u in tree.phi_right
                if 1 <= len(u) <= 4 and all(unicodedata.category(ch).startswith("L") for ch in u)
            }
            if tree is not None
            else set()
        )
        # Rank endings by productivity-weighted coherence + tree confirmation + partner-overlap promotion
        min_coh = 0.35 if len(span_freq) < 400 else 0.16
        min_shared_inf = max(2, min(4, min_stems_inf))
        large_corpus = len(span_freq) >= 2000
        core_inf: dict[str, float] = {}
        for end, astems in ending_alt_stems.items():
            if end in boundary_set:
                continue
            n_alt = len(astems)
            if n_alt < min_stems_inf:
                continue
            if large_corpus and len(end) == 4 and n_alt < max(min_stems_inf, 12):
                continue
            coh = n_alt / max(1, len(ending_all_stems[end]))
            in_tree = end in tree_phi_r
            tree_qual = in_tree and (
                (not large_corpus and n_alt >= max(3, min_stems_inf))
                or (large_corpus and n_alt >= max(20, min_stems_inf) and coh >= 0.06)
            )
            if coh >= min_coh or tree_qual:
                other_cands = {
                    other_e
                    for st in astems
                    for other_e in multi_ending_stems[st]
                    if other_e != end
                }
                shared_best = 0
                for other_e in other_cands:
                    shared_best = max(shared_best, len(astems & ending_alt_stems.get(other_e, astems)))
                if shared_best >= min_shared_inf:
                    core_inf[end] = math.sqrt(coh) * (math.log1p(n_alt) ** 2) * (1.30 if in_tree else 1.0)

        inf_cands: list[tuple[float, str]] = [(sc, end) for end, sc in core_inf.items()]
        for end, astems in ending_alt_stems.items():
            if end in boundary_set or end in core_inf or len(astems) < min_stems_inf:
                continue
            if large_corpus and len(end) == 4 and len(astems) < max(min_stems_inf, 12):
                continue
            best_promo = 0.0
            in_tree = end in tree_phi_r
            for core_p in core_inf:
                core_stems = ending_alt_stems[core_p]
                shared = len(astems & core_stems)
                if shared >= min_shared_inf and (shared / max(1, len(core_stems))) >= 0.50:
                    sc = (shared / max(1, len(core_stems))) * (math.log1p(len(astems)) ** 2) * (1.25 if in_tree else 1.0)
                    if sc > best_promo:
                        best_promo = sc
            if best_promo > 0.0:
                inf_cands.append((best_promo, end))
        inf_cands.sort(reverse=True)
        paradigm_suffixes = sorted(
            [e for _, e in inf_cands[:120]],
            key=lambda s: (-len(s), s),
        )
        paradigm_set = set(paradigm_suffixes)

        # Refine alternating_stems strictly against verified paradigm_suffixes (+ "")
        alternating_stems: set[str] = set()
        allowed_endings = paradigm_set | {""}
        for st, vends in multi_ending_stems.items():
            matched_e = vends & allowed_endings
            # Require at least one non-empty paradigm suffix AND >= 2 total endings in allowed_endings
            if len(matched_e) >= 2 and any(e != "" for e in matched_e):
                # Suppress sub-stems inside longer cohesive stems unless shorter stem has stronger support
                alternating_stems.add(st)

        # Suppress accidental prefix sub-stems whose only extra chars are part of a longer alternating stem
        # (e.g. keep `あたたか` rather than `あたた` if `あたたか` has the real paradigm)
        pruned_alt: set[str] = set()
        for st in alternating_stems:
            ec = stem_endings[st]
            # If st always extends into one dominant char c (e.g. st[:-1] -> c), prefer longer stem
            top_e, top_c = ec.most_common(1)[0]
            if len(top_e) >= 2 and (st + top_e[0]) in alternating_stems and top_c > 0.75 * stem_total_mass[st]:
                continue
            pruned_alt.add(st)
        alternating_stems = pruned_alt

        # Discover productive outer clitics/suffixes `p2` attaching outside already-inflected stems
        outer_tot: Counter[str] = Counter()
        outer_sb: Counter[str] = Counter()
        outer_inf_mass: Counter[str] = Counter()
        outer_inf_bases: dict[str, set[str]] = defaultdict(set)
        outer_partners: dict[str, set[str]] = defaultdict(set)
        max_p1_len = max((len(p) for p in paradigm_suffixes), default=0)
        for sp, fr in span_freq.items():
            for l2 in (1, 2):
                if len(sp) <= l2 + 1:
                    continue
                p2 = sp[-l2:]
                if (
                    not all(unicodedata.category(c).startswith("L") for c in p2)
                    or p2 in alternating_stems
                    or p2 in boundary_set
                    or any(c in boundary_set for c in p2)
                ):
                    continue
                outer_tot[p2] += fr
                base = sp[:-l2]
                if base in span_freq:
                    outer_sb[p2] += fr
                    max_l1 = min(max_p1_len, len(base) - 2)
                    for l1 in range(1, max_l1 + 1):
                        p1 = base[-l1:]
                        if p1 != p2 and p1 in paradigm_set and base[:-l1] in alternating_stems:
                            outer_inf_mass[p2] += fr
                            outer_inf_bases[p2].add(base)
                            outer_partners[p2].add(p1)
                            break
        min_outer_partners = 2 if not large_corpus else 8
        min_outer_bases = 2 if not large_corpus else max(20, min_stems_inf * 2)
        min_outer_inf_ratio = 0.15 if not large_corpus else 0.20
        ranked_outers = sorted(
            (
                (outer_inf_mass[p2], p2)
                for p2, partners in outer_partners.items()
                if len(partners) >= min_outer_partners
                and len(outer_inf_bases[p2]) >= min_outer_bases
                and (outer_inf_mass[p2] / max(1, outer_tot[p2])) >= min_outer_inf_ratio
                and (outer_sb[p2] / max(1, outer_tot[p2])) >= 0.38
                and outer_inf_mass[p2] >= min_freq * 2
                and span_freq.get(p2, 0) < outer_inf_mass[p2]
            ),
            reverse=True,
        )[:24]
        raw_outers = {p2 for _, p2 in ranked_outers}
        productive_outers: set[str] = {
            p2 for p2 in raw_outers if not (len(p2) == 2 and p2[-1] in raw_outers)
        }
        # Iteratively prune composite suffixes `pref + p2` (`いよ`, `だよ`, `くないよ`) to strict minimal units
        if productive_outers:
            changed = True
            while changed:
                changed = False
                cur_set = set(paradigm_suffixes) | boundary_set
                kept_sufs: list[str] = []
                for s in paradigm_suffixes:
                    pruned_comp = False
                    for l2 in (2, 1):
                        if len(s) > l2 and s[-l2:] in productive_outers and s[:-l2] in cur_set:
                            pruned_comp = True
                            break
                    if pruned_comp:
                        changed = True
                    else:
                        kept_sufs.append(s)
                paradigm_suffixes = kept_sufs
            paradigm_set = set(paradigm_suffixes)

        # High-cohesion compound peak splitting for long unsplit spans (`len >= 5`)
        h_peak = max(1.35, min(2.2, 0.45 * math.log(max(5, n_types))))
        span_split_memo: dict[str, list[str]] = {}
        max_p1_len = max((len(p) for p in paradigm_suffixes), default=0)

        def _split_span_paradigms(span: str) -> list[str]:
            cached_sp = span_split_memo.get(span)
            if cached_sp is not None:
                return cached_sp
            if span in boundary_set or len(span) < 3:
                res = [span]
                span_split_memo[span] = res
                return res
            # Peel productive outer clitic first (`あたたかいよ` -> `あたたかい` + `よ` -> `あたたか` + `い` + `よ`)
            for l2 in (2, 1):
                if len(span) >= l2 + 2:
                    p2 = span[-l2:]
                    if p2 in productive_outers:
                        base = span[:-l2]
                        base_ok = (
                            base in span_freq
                            or any(base[:k] in alternating_stems and base[k:] in paradigm_set for k in range(2, len(base)))
                            or any(
                                base[-l1:] in paradigm_set and base[:-l1] in span_freq
                                for l1 in range(1, min(max_p1_len, len(base) - 1) + 1)
                            )
                        )
                        if base_ok:
                            res = _split_span_paradigms(base) + [p2]
                            span_split_memo[span] = res
                            return res
            # Longest alternating stem match from left (`stem | ending`)
            best_stem = ""
            best_end = ""
            for k in range(min(len(span) - 1, 10), 1, -1):
                st = span[:k]
                ed = span[k:]
                if st in alternating_stems and ed in paradigm_set:
                    best_stem, best_end = st, ed
                    break
            if best_stem:
                res = [best_stem, best_end]
                span_split_memo[span] = res
                return res
            # Check compound inflectional tail (e.g. `あまく` + `ない` or `あま` + `く` + `ない`)
            for k in range(min(len(span) - 1, 10), 1, -1):
                st = span[:k]
                rem_ed = span[k:]
                if st in alternating_stems:
                    # Check if rem_ed decomposes purely into verified paradigm suffixes
                    for l1 in range(1, min(max_p1_len, len(rem_ed)) + 1):
                        p1 = rem_ed[:l1]
                        if p1 in paradigm_set:
                            if l1 == len(rem_ed):
                                res = [st, rem_ed]
                                span_split_memo[span] = res
                                return res
                            if rem_ed[l1:] in paradigm_set:
                                res = [st, p1, rem_ed[l1:]]
                                span_split_memo[span] = res
                                return res
            # Optional bilateral compound peak split for long cohesive spans (>= 6 chars)
            if len(span) >= 6:
                best_i = -1
                best_s = 0.0
                for split_i in range(2, len(span) - 1):
                    lp = span[max(0, split_i - 4) : split_i]
                    rp = span[split_i : min(len(span), split_i + 4)]
                    hl_p = h_left.get(rp, 0.0)
                    hr_p = h_right.get(lp, 0.0)
                    if hr_p >= h_peak and hl_p >= h_peak:
                        sc = hr_p + hl_p
                        if sc > best_s and span[:split_i] in span_freq and span[split_i:] in span_freq:
                            best_s = sc
                            best_i = split_i
                if best_i > 0:
                    res = _split_span_paradigms(span[:best_i]) + _split_span_paradigms(span[best_i:])
                    span_split_memo[span] = res
                    return res
            res = [span]
            span_split_memo[span] = res
            return res

        split_cache: dict[str, list[str]] = {}
        for ch_str, bspans in chunk_to_bspans.items():
            atoms: list[str] = []
            for sp in bspans:
                atoms.extend(_split_span_paradigms(sp))
            split_cache[ch_str] = atoms

        return boundary_units, paradigm_suffixes, alternating_stems, short_free_lefts, split_cache, strong_anchors, productive_outers

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 8192,
        min_freq: int = 2,
        max_unique_chunks: int = 250_000,
        max_piece_bytes: int = 18,
        tree: GrowingUnitTree | None = None,
        max_entropy_chunks: int = 60_000,
        em_iters: int = 3,
        max_frame_samples: int = 80_000,
    ) -> MinimalSubstitutionTokenizer:
        """Fit a lossless MinimalSubstitutionTokenizer strictly from raw corpus statistics."""
        text_list = [t for t in texts if t]
        chunk_freq: Counter[str] = Counter()
        char_freq: Counter[str] = Counter()

        for txt in text_list:
            for ch in txt:
                if ord(ch) >= 0x80:
                    char_freq[ch] += 1
            for c in _iter_chunks(txt):
                if not c.isspace() and len(c) <= 64 and _is_pure_content(c):
                    chunk_freq[c] += 1
                elif len(c) <= 16 and not c.isspace():
                    # Keep short punctuation runs for char accounting
                    for ch in c:
                        if ord(ch) >= 0x80:
                            char_freq[ch] += 1

        boundary_units, paradigm_suffixes, alternating_stems, short_free_lefts, split_cache, strong_anchors, productive_outers = (
            cls._discover_boundaries_and_paradigms(
                chunk_freq,
                tree=tree,
                min_freq=min_freq,
                max_entropy_chunks=max_entropy_chunks,
            )
        )
        boundary_set = set(boundary_units)
        paradigm_set = set(paradigm_suffixes)

        # Aggregate atomic segment counts post-split
        seg_freq: Counter[str] = Counter()
        for ch_str, fr in chunk_freq.most_common(max_unique_chunks):
            atoms = split_cache.get(ch_str)
            if atoms is None:
                atoms = [ch_str]
            for a in atoms:
                if a:
                    seg_freq[a] += fr

        def _is_indep_seg(s: str) -> bool:
            if not s:
                return False
            if s in seg_freq and seg_freq[s] >= min_freq:
                return True
            for k in range(2, len(s)):
                if s[:k] in alternating_stems and s[k:] in paradigm_set:
                    return True
            return False

        # Forbidden glued patterns (Supreme Principle: pure structural rules from B_conn & S_inf)
        def _is_forbidden_glue(piece: str) -> bool:
            lp = len(piece)
            if lp < 2:
                return False
            # 1. Forbid crossing alternating_stem + paradigm_suffix (`あまい`, `walked`, `walking`)
            for k in range(2, lp):
                if piece[:k] in alternating_stems and piece[k:] in paradigm_set:
                    return True
            # 1b. Forbid productive outer clitics fused onto another suffix, boundary unit, or independent segment (`いよ`, `だよ`, `くないよ`)
            for l2 in (2, 1):
                if lp > l2:
                    p2 = piece[-l2:]
                    if p2 in productive_outers:
                        base = piece[:-l2]
                        if base in paradigm_set or base in boundary_set or base in productive_outers:
                            return True
                        if piece not in alternating_stems and len(base) >= 2 and _is_indep_seg(base):
                            return True
            seg_c = seg_freq.get(piece, 0)
            # 2. Forbid synthesized sub-spans or non-atomic segments starting with a boundary char (`はお`),
            #    and forbid leading boundary connector attached to an independent segment (`はあまい`, `はあたたかい`)
            if piece[0] in boundary_set and seg_c < min_freq:
                return True
            if piece[0] in strong_anchors and lp == 2 and seg_c < max(min_freq, int(seg_freq.get(piece[0], 0) * 0.0005)):
                return True
            if piece[0] in boundary_set and lp >= 3 and _is_indep_seg(piece[1:]):
                if not (seg_c >= max(min_freq, 3) and seg_freq.get(piece[1:], 0) < 3 * seg_c):
                    return True
            # 3. Forbid trailing boundary connector attached to an independent/free stem or open-slot strong anchor (`コアラは`, `土鍋は`)
            if piece[-1] in boundary_set:
                left_s = piece[:-1]
                if (len(left_s) >= 2 and _is_indep_seg(left_s)) or left_s in short_free_lefts:
                    if not (seg_c >= max(min_freq, 3) and seg_freq.get(left_s, 0) < 3 * seg_c):
                        return True
                if piece[-1] in strong_anchors and len(left_s) >= 2 and not (
                    seg_c >= min_freq
                    and (
                        seg_freq.get(left_s, 0) == 0
                        or (
                            chunk_freq.get(piece, 0) >= max(min_freq * 2, 4)
                            and chunk_freq.get(piece, 0) > chunk_freq.get(left_s, 0) * 2
                        )
                    )
                ):
                    return True
            # 4. Forbid internal boundary split joining independent segments or strong-anchor clauses (`りんごとりんご`, `土鍋はあおい`)
            for i in range(1, lp - 1):
                if piece[i] in boundary_set:
                    l_s, r_s = piece[:i], piece[i + 1 :]
                    if len(l_s) >= 2 and len(r_s) >= 2 and _is_indep_seg(l_s) and _is_indep_seg(r_s):
                        if not (
                            seg_c >= max(min_freq, 3)
                            and seg_freq.get(l_s, 0) < 3 * seg_c
                            and seg_freq.get(r_s, 0) < 3 * seg_c
                        ):
                            return True
                    if (
                        piece[i] in strong_anchors
                        and len(l_s) >= 2
                        and len(r_s) >= 2
                        and _is_indep_seg(r_s)
                        and not (seg_c >= max(min_freq * 4, 8) and seg_freq.get(l_s, 0) == 0)
                    ):
                        return True
            return False

        n_special = len(UNIT_SPECIAL_TOKENS)
        target_pieces = max(0, vocab_size - n_special - 256)

        protected: set[str] = set()
        # Protect whitespace + common punct chars (as multi-byte UTF-8 or useful tokens) + frequent non-ASCII chars
        max_char_prot = max(1, target_pieces // 3)
        for ch in [" ", "\n"]:
            if len(protected) < target_pieces:
                protected.add(ch)
        for ch, cf in char_freq.most_common():
            if len(protected) >= max_char_prot:
                break
            if cf >= min_freq and len(ch.encode("utf-8")) <= max_piece_bytes:
                protected.add(ch)
        for b in boundary_units:
            if len(b.encode("utf-8")) <= max_piece_bytes and len(protected) < target_pieces:
                protected.add(b)
        for s in paradigm_suffixes:
            if len(s.encode("utf-8")) <= max_piece_bytes and len(protected) < target_pieces:
                protected.add(s)
        for p2 in productive_outers:
            if len(p2.encode("utf-8")) <= max_piece_bytes and len(protected) < target_pieces:
                protected.add(p2)

        # Ensure all single chars present in top segments with >= min_freq exist
        atom_char_cnt: Counter[str] = Counter()
        for seg, fr in seg_freq.items():
            for ch in seg:
                if ord(ch) >= 0x80:
                    atom_char_cnt[ch] += fr
        for ch, cf in atom_char_cnt.most_common():
            if len(protected) >= max_char_prot:
                break
            if cf >= min_freq and len(ch.encode("utf-8")) <= max_piece_bytes:
                protected.add(ch)

        cand_counts: Counter[str] = Counter()
        for p in protected:
            if len(p) == 1 and p not in boundary_set and p not in paradigm_set:
                cand_counts[p] = max(min_freq, seg_freq.get(p, 0), int(0.10 * char_freq.get(p, 0)))
            else:
                cand_counts[p] = max(min_freq, seg_freq.get(p, char_freq.get(p, min_freq)))

        for seg, fr in seg_freq.most_common():
            if fr < min_freq or len(seg.encode("utf-8")) > max_piece_bytes:
                continue
            if len(seg) == 1:
                if ord(seg) >= 0x80 and len(protected) < max_char_prot:
                    protected.add(seg)
                cand_counts[seg] += fr
                continue
            if not _is_forbidden_glue(seg):
                cand_counts[seg] += fr
                if seg in alternating_stems and len(protected) < target_pieces // 2:
                    protected.add(seg)
            # Also extract safe internal sub-spans (2..6 chars) for long compound/unseen generalization
            if 3 <= len(seg) <= 12:
                for sub_len in range(2, min(7, len(seg))):
                    for i in range(len(seg) - sub_len + 1):
                        sub = seg[i : i + sub_len]
                        if sub[0] in boundary_set or sub[-1] in boundary_set:
                            continue
                        if len(sub.encode("utf-8")) <= max_piece_bytes and not _is_forbidden_glue(sub):
                            cand_counts[sub] += fr

        # Trim initial candidate pool before EM
        max_pool = max(target_pieces * 2, target_pieces + 4096)
        kept_items: list[tuple[str, int]] = []
        for p in protected:
            kept_items.append((p, max(1, cand_counts[p])))
        non_prot = [
            (p, cnt)
            for p, cnt in cand_counts.most_common()
            if p not in protected and (len(p) == 1 or (cnt >= min_freq and not _is_forbidden_glue(p)))
        ]
        for p, cnt in non_prot[: max(0, max_pool - len(kept_items))]:
            kept_items.append((p, cnt))

        def _piece_cost(p: str) -> float:
            # Proven MDL split costs: cheap functional boundaries/paradigms/clitics keep
            # accidental boundary bigrams (`はあ`, `はさ`) suppressed while keeping cohesive stems intact.
            if p in paradigm_set or p in productive_outers:
                return 0.5
            if p in boundary_set:
                return 1.0
            return 3.2 if len(p) == 1 else 2.5

        piece_scores: dict[str, float] = {}
        tot_mass = float(max(1, sum(cnt for _, cnt in kept_items)))
        for p, cnt in kept_items:
            lp = math.log(max(cnt, 1e-3) / tot_mass) - _piece_cost(p)
            piece_scores[p] = lp

        # 4. Exact Viterbi Unigram EM over weighted atomic segments
        em_segs = [
            (seg, fr)
            for seg, fr in seg_freq.most_common(200_000)
            if len(seg) >= 2 and fr >= min_freq
        ]

        def _viterbi_pieces(word: str, scores: dict[str, float], max_l: int) -> list[str]:
            n_w = len(word)
            dp = [-1e18] * (n_w + 1)
            back = [0] * (n_w + 1)
            dp[0] = 0.0
            for j in range(1, n_w + 1):
                i_start = max(0, j - max_l)
                best_sc = dp[j - 1] - 24.0
                best_i = j - 1
                for i in range(i_start, j):
                    sub = word[i:j]
                    sc = scores.get(sub)
                    if sc is not None:
                        cand = dp[i] + sc
                        if cand > best_sc:
                            best_sc = cand
                            best_i = i
                    elif j - i == 1:
                        cand = dp[i] - 22.0
                        if cand > best_sc:
                            best_sc = cand
                            best_i = i
                dp[j] = best_sc
                back[j] = best_i
            res: list[str] = []
            cur = n_w
            while cur > 0:
                prv = back[cur]
                res.append(word[prv:cur])
                cur = prv
            res.reverse()
            return res

        for it in range(max(1, em_iters)):
            max_l = max((len(p) for p in piece_scores), default=1)
            expected: Counter[str] = Counter()
            for p in protected:
                expected[p] += 1
            for seg, fr in em_segs:
                for tok in _viterbi_pieces(seg, piece_scores, max_l):
                    if tok in piece_scores:
                        expected[tok] += fr
            # Prune step
            if it == em_iters - 1:
                keep_n = target_pieces
            else:
                keep_n = max(target_pieces, int(target_pieces + (len(piece_scores) - target_pieces) * 0.5))

            next_scores: dict[str, float] = {}
            tot_exp = float(max(1, sum(expected.values())))
            for p in protected:
                if len(next_scores) < keep_n:
                    next_scores[p] = math.log(max(expected[p], 1) / tot_exp) - _piece_cost(p)
            multi_ranked = [
                (expected[p] * (len(p) ** 0.5), p)
                for p in piece_scores
                if p not in protected and expected[p] >= min_freq
            ]
            multi_ranked.sort(reverse=True)
            for _, p in multi_ranked[: max(0, keep_n - len(next_scores))]:
                next_scores[p] = math.log(max(expected[p], 1) / tot_exp) - _piece_cost(p)
            piece_scores = next_scores

        # Finalize ordered pieces (sorted by descending logp for cleanliness)
        sorted_pieces = sorted(piece_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:target_pieces]
        pieces = [p for p, _ in sorted_pieces]
        piece_logp = [float(lp) for _, lp in sorted_pieces]

        tok = cls(
            pieces=pieces,
            piece_logp=piece_logp,
            special_tokens=UNIT_SPECIAL_TOKENS,
            boundary_units=boundary_units,
            paradigm_suffixes=paradigm_suffixes,
            alternating_stems=sorted(alternating_stems),
            outer_clitics=sorted(productive_outers),
            frame_fillers={},
        )

        # 5. Populate paradigmatic context frames from corpus sequences (language-agnostic)
        tok._populate_frames(text_list[:max_frame_samples])
        return tok

    def _populate_frames(self, texts: list[str], *, max_frames: int = 8000, top_fillers: int = 24) -> None:
        anchor_left = self.boundary_set | {_BOS_FRAME}
        anchor_right = self.boundary_set | self.paradigm_suffix_set | {_EOS_FRAME}
        # Frequent 1-token neighbors (e.g., `a`, `the`, `is`) also serve as valid spaced anchors
        token_freq: Counter[str] = Counter()
        tokenized_seqs: list[list[str]] = []
        for txt in texts:
            us = [u for u in self.tokenize_units(txt) if u and not u.isspace()]
            if us:
                tokenized_seqs.append(us)
                for u in us:
                    token_freq[u] += 1

        freq_anchors = {
            u for u, c in token_freq.most_common(64) if len(u) <= 4 and c >= max(3, len(tokenized_seqs) // 200)
        }
        anchor_left |= freq_anchors
        anchor_right |= freq_anchors

        frame_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for us in tokenized_seqs:
            n_u = len(us)
            for i, x in enumerate(us):
                if not _is_pure_content(x) or x in self.boundary_set or x in self.paradigm_suffix_set:
                    continue
                l_ctx = _BOS_FRAME if i == 0 else us[i - 1]
                r_ctx = _EOS_FRAME if i + 1 == n_u else us[i + 1]
                if not _is_pure_content(l_ctx) and l_ctx != _BOS_FRAME:
                    l_ctx = _BOS_FRAME
                if not _is_pure_content(r_ctx) and r_ctx != _EOS_FRAME:
                    r_ctx = _EOS_FRAME
                if l_ctx in anchor_left or r_ctx in anchor_right:
                    frame_counts[f"{l_ctx}\t{r_ctx}"][x] += 1
                    frame_counts[f"*\t{r_ctx}"][x] += 1

        ranked_frames = sorted(
            ((sum(cnt.values()), fk, cnt) for fk, cnt in frame_counts.items() if len(cnt) >= 2),
            reverse=True,
        )[:max_frames]
        self.frame_fillers = {
            fk: [u for u, _ in cnt.most_common(top_fillers)]
            for _, fk, cnt in ranked_frames
        }
        self._unit_to_frames = defaultdict(list)
        self._inner_para_set = self.paradigm_suffix_set - self.outer_clitic_set
        self._max_para_len = max((len(p) for p in self._inner_para_set), default=0)
        self._alt_stem_tid = {
            st: self._piece_to_id[st] for st in self._alt_stem_set if st in self._piece_to_id
        }
        self._max_alt_len = max((len(st) for st in self._alt_stem_tid), default=0)
        for fk, fillers in self.frame_fillers.items():
            for fl in fillers:
                self._unit_to_frames[fl].append(fk)

    # ------------------------------------------------------------------
    # Exact Viterbi DP Encoding, Decoding & Unit Segmentation
    # ------------------------------------------------------------------

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        direct = self._piece_to_id.get(chunk)
        if direct is not None and len(chunk) >= 1:
            # Verify no better multi-token Viterbi path exists only if len >= 2? Direct is O(1) unless len >= 2;
            # Actually run exact Viterbi for multi-char chunks so `あまい` never bypasses `あま + い` if present
            if len(chunk) == 1:
                res = [direct]
                self._chunk_cache[chunk] = res
                return res

        n_c = len(chunk)
        if n_c == 0:
            return []

        p2i = self._piece_to_id
        id2lp = self._id_to_logp
        max_l = self._max_piece_len
        alt_tid = self._alt_stem_tid
        para_set = self._inner_para_set
        max_para_l = self._max_para_len
        max_alt_l = self._max_alt_len
        dp = [-1e18] * (n_c + 1)
        back_pos = [0] * (n_c + 1)
        back_ids: list[list[int]] = [[] for _ in range(n_c + 1)]
        dp[0] = 0.0

        for j in range(1, n_c + 1):
            i_start = max(0, j - max_l)
            best_sc = -1e18
            best_i = j - 1
            best_tok: list[int] = []
            for i in range(i_start, j):
                sub = chunk[i:j]
                tid = p2i.get(sub)
                if tid is not None:
                    sc = dp[i] + id2lp.get(tid, -10.0)
                    if sc > best_sc:
                        best_sc = sc
                        best_i = i
                        best_tok = [tid]
                elif j - i == 1:
                    raw = sub.encode("utf-8")
                    b_ids = [self.byte_offset + b for b in raw]
                    sc = dp[i] - 24.0 * len(b_ids)
                    if sc > best_sc:
                        best_sc = sc
                        best_i = i
                        best_tok = b_ids
            if alt_tid and para_set and max_para_l > 0 and max_alt_l >= 2 and j >= 3:
                for el in range(1, min(max_para_l, j - 2) + 1):
                    ed = chunk[j - el : j]
                    if ed in para_set:
                        tid_ed = p2i.get(ed)
                        if tid_ed is not None:
                            lp_ed = id2lp.get(tid_ed, -10.0)
                            split_k = j - el
                            m_start = max(0, split_k - max_alt_l)
                            for i in range(m_start, split_k - 1):
                                if chunk[i:j] in p2i:
                                    continue
                                tid_st = alt_tid.get(chunk[i:split_k])
                                if tid_st is not None:
                                    sc = dp[i] + id2lp.get(tid_st, -10.0) + lp_ed + 2.0
                                    if sc > best_sc:
                                        best_sc = sc
                                        best_i = i
                                        best_tok = [tid_st, tid_ed]
            dp[j] = best_sc
            back_pos[j] = best_i
            back_ids[j] = best_tok

        rev_toks: list[list[int]] = []
        cur = n_c
        while cur > 0:
            rev_toks.append(back_ids[cur])
            cur = back_pos[cur]
        rev_toks.reverse()
        out = [tid for grp in rev_toks for tid in grp]

        if len(self._chunk_cache) > 500_000:
            self._chunk_cache.clear()
        self._chunk_cache[chunk] = out
        return out

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for part in _SPECIAL_RE.split(text):
            if not part:
                continue
            sp_id = self.special_to_id.get(part)
            if sp_id is not None:
                out.append(sp_id)
                continue
            for chunk in _iter_chunks(part):
                out.extend(self._encode_chunk(chunk))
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
        """Segment `text` into valid UTF-8 strings (`''.join(units) == text`)."""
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
                continue
        if pending:
            units.append(pending.decode("utf-8", errors="replace"))
        return units

    # ------------------------------------------------------------------
    # Online Dynamic Sprouting & Paradigmatic Neighbor Retrieval (A2)
    # ------------------------------------------------------------------

    def paradigmatic_neighbors_for_frame(
        self,
        left_ctx: str = "",
        right_ctx: str = "",
        *,
        top_k: int = 5,
        exclude: str = "",
    ) -> list[str]:
        """Return frequent fillers observed in `(left_ctx, ___, right_ctx)` or `(*, ___, right_ctx)`."""
        scores: Counter[str] = Counter()
        l_key = left_ctx or _BOS_FRAME
        r_key = right_ctx or _EOS_FRAME
        exact_list = self.frame_fillers.get(f"{l_key}\t{r_key}", [])
        for rank, u in enumerate(exact_list):
            if u != exclude:
                scores[u] += max(1, len(exact_list) - rank) * 2
        right_list = self.frame_fillers.get(f"*\t{r_key}", [])
        for rank, u in enumerate(right_list):
            if u != exclude:
                scores[u] += max(1, len(right_list) - rank)
        return [u for u, _ in scores.most_common(top_k)]

    def paradigmatic_neighbors(self, unit: str, top_k: int = 5) -> list[str]:
        """Return units sharing the highest frame overlap with `unit`."""
        fks = self._unit_to_frames.get(unit, [])
        if not fks:
            return []
        scores: Counter[str] = Counter()
        for fk in fks:
            weight = 2 if not fk.startswith("*\t") else 1
            for nbr in self.frame_fillers.get(fk, []):
                if nbr != unit:
                    scores[nbr] += weight
        return [u for u, _ in scores.most_common(top_k)]

    def sprout_unit(
        self,
        unit: str,
        *,
        logp: float | None = None,
        left_ctx: str = "",
        right_ctx: str = "",
    ) -> tuple[int, bool, list[int], list[int]]:
        """Register unseen `unit` at the tail with compositional + frame-neighbor metadata."""
        if not unit:
            return 0, False, [], []
        l_key = left_ctx or _BOS_FRAME
        r_key = right_ctx or _EOS_FRAME
        fk_exact = f"{l_key}\t{r_key}"
        fk_right = f"*\t{r_key}"

        existing = self._piece_to_id.get(unit)
        if existing is not None:
            for fk in (fk_exact, fk_right):
                lst = self.frame_fillers.setdefault(fk, [])
                if unit not in lst:
                    lst.append(unit)
                if fk not in self._unit_to_frames[unit]:
                    self._unit_to_frames[unit].append(fk)
            return existing, False, [], []

        constituent_ids = self._encode_chunk(unit)
        const_logp = sum(self._id_to_logp.get(cid, -16.0) for cid in constituent_ids)
        target_logp = float(logp) if logp is not None else max(self._default_sprout_logp(), const_logp + 2.0)

        neighbor_units = self.paradigmatic_neighbors_for_frame(
            left_ctx, right_ctx, top_k=6, exclude=unit
        )
        neighbor_ids = [
            self._piece_to_id[nu] for nu in neighbor_units if nu in self._piece_to_id
        ]

        new_id = len(self.token_bytes)
        raw_b = unit.encode("utf-8")
        self.pieces.append(unit)
        self.piece_logp.append(target_logp)
        self.token_bytes.append(raw_b)
        self.itos.append(unit)
        self.stoi[unit] = new_id
        self._piece_to_id[unit] = new_id
        self._id_to_logp[new_id] = target_logp
        if len(unit) > self._max_piece_len:
            self._max_piece_len = len(unit)

        for fk in (fk_exact, fk_right):
            lst = self.frame_fillers.setdefault(fk, [])
            if unit not in lst:
                lst.append(unit)
            if fk not in self._unit_to_frames[unit]:
                self._unit_to_frames[unit].append(fk)

        self._chunk_cache.clear()
        return new_id, True, constituent_ids, neighbor_ids

    def observe_and_sprout(self, text: str, *, min_count: int = 1) -> list[dict[str, Any]]:
        """Detect unseen multi-char spans inside productive frames and dynamically sprout them."""
        if not text:
            return []

        raw_units = self.tokenize_units(text)
        # Keep non-whitespace units paired with original raw position
        tokens = [u for u in raw_units if u and not u.isspace() and u not in self.special_tokens]
        if not tokens:
            return []

        # Also check content chunks directly for spaced unknown words (`kumquat` -> `['kum', 'qu', 'at']`)
        sprouted: list[dict[str, Any]] = []
        seen_this_call: set[str] = set()

        def _try_sprout(cand: str, l_ctx: str, r_ctx: str) -> None:
            if not cand or len(cand) < 2 or len(cand) > 16 or cand in seen_this_call:
                return
            if not _is_pure_content(cand):
                return
            if cand in self._piece_to_id or cand in self.boundary_set or cand in self.paradigm_suffix_set:
                return
            seen_this_call.add(cand)
            self._pending_sprout[cand] += 1
            if self._pending_sprout[cand] < min_count:
                return
            uid, is_new, c_ids, n_ids = self.sprout_unit(
                cand, left_ctx=l_ctx, right_ctx=r_ctx
            )
            if is_new:
                sprouted.append({
                    "unit": cand,
                    "token_id": uid,
                    "constituent_ids": c_ids,
                    "neighbor_ids": n_ids,
                    "neighbors": self.paradigmatic_neighbors_for_frame(
                        l_ctx, r_ctx, top_k=5, exclude=cand
                    ),
                    "frame": (l_ctx or _BOS_FRAME, r_ctx or _EOS_FRAME),
                })

        # Pass 1: Spaced whole content chunks that fractured into >= 2 pieces without B_conn / S_inf
        non_ws_chunks = [c for c in _iter_chunks(text) if c and not c.isspace() and _is_pure_content(c)]
        for c_idx, ch_str in enumerate(non_ws_chunks):
            c_units = self.tokenize_units(ch_str)
            if len(c_units) >= 2 and ch_str not in self._piece_to_id:
                has_protected_split = any(
                    u in self.boundary_set or u in self.paradigm_suffix_set for u in c_units
                )
                if not has_protected_split:
                    # Obtain neighboring non-whitespace units around this chunk
                    l_ctx = _BOS_FRAME
                    if c_idx > 0:
                        prev_u = self.tokenize_units(non_ws_chunks[c_idx - 1])
                        if prev_u:
                            l_ctx = prev_u[-1]
                    r_ctx = _EOS_FRAME
                    if c_idx + 1 < len(non_ws_chunks):
                        nxt_u = self.tokenize_units(non_ws_chunks[c_idx + 1])
                        if nxt_u:
                            r_ctx = nxt_u[0]
                    _try_sprout(ch_str, l_ctx, r_ctx)

        # Pass 2: Unseen spans (pure 1-char runs OR mixed char+subword runs like `['ザ', 'クロ']`) inside anchor frames
        tokens = [u for u in self.tokenize_units(text) if u and not u.isspace() and u not in self.special_tokens]
        anchors_set = self.boundary_set | self.paradigm_suffix_set
        n_t = len(tokens)
        i = 0
        while i < n_t:
            u = tokens[i]
            if _is_pure_content(u) and u not in anchors_set:
                j = i + 1
                while j < n_t and _is_pure_content(tokens[j]) and tokens[j] not in anchors_set:
                    j += 1
                span_toks = tokens[i:j]
                span_str = "".join(span_toks)
                if 2 <= len(span_toks) <= 8 and 2 <= len(span_str) <= 12 and any(len(t) == 1 for t in span_toks):
                    l_raw = _BOS_FRAME if i == 0 else tokens[i - 1]
                    r_raw = _EOS_FRAME if j == n_t else tokens[j]
                    l_ctx = l_raw if (_is_pure_content(l_raw) or l_raw == _BOS_FRAME) else _BOS_FRAME
                    r_ctx = r_raw if (_is_pure_content(r_raw) or r_raw == _EOS_FRAME) else _EOS_FRAME
                    valid_frame = (
                        l_ctx in self.boundary_set
                        or r_ctx in self.boundary_set
                        or r_ctx in self.paradigm_suffix_set
                        or f"{l_ctx}\t{r_ctx}" in self.frame_fillers
                        or f"*\t{r_ctx}" in self.frame_fillers
                    )
                    if valid_frame:
                        _try_sprout(span_str, l_ctx, r_ctx)
                i = j
            else:
                i += 1

        return sprouted

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "minimal_substitution_v1",
            "special_tokens": self.special_tokens,
            "pieces": self.pieces,
            "piece_logp": [round(lp, 6) for lp in self.piece_logp],
            "boundary_units": self.boundary_units,
            "paradigm_suffixes": self.paradigm_suffixes,
            "alternating_stems": self.alternating_stems,
            "outer_clitics": self.outer_clitics,
            "frame_fillers": self.frame_fillers,
            "vocab_size": len(self),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MinimalSubstitutionTokenizer:
        return cls(
            pieces=list(d.get("pieces", [])),
            piece_logp=[float(x) for x in d.get("piece_logp", [])],
            special_tokens=list(d.get("special_tokens", UNIT_SPECIAL_TOKENS)),
            boundary_units=list(d.get("boundary_units", [])),
            paradigm_suffixes=list(d.get("paradigm_suffixes", [])),
            alternating_stems=list(d.get("alternating_stems", [])),
            outer_clitics=list(d.get("outer_clitics", [])),
            frame_fillers=dict(d.get("frame_fillers", {})),
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MinimalSubstitutionTokenizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
