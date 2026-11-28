"""Zero-Knowledge Meaning-Grounded & Syntax-Grounded Word Segmentation (`baby_mind/segmentation.py`).

Design Principle (v2.1 — Unified Meaning-Grounded MDL without Ad-hoc Branching):
- Uses ONLY innate primitives allowed by Design Doc §2.2.1: Unicode script classes,
  max substring window `L_max = 12`, bounded table `MAX_SUBSTR_ENTRIES = 50_000`.
- A word is an autonomous character sequence carrying grounded meaning or syntactic function:
  1. Bigram / Trigram Cohesion (`_is_bonded`): Szymkiewicz-Simpson bigram overlap
     (`cnt(ab) / min(cnt(a), cnt(b))`) prevents slicing inside cohesive morphemes
     before any boundary voting occurs.
  2. Emergent Gap-Induced Connectors: differential `SequenceMatcher` alignment across
     recent utterances extracts multi-char chunks first; single characters repeatedly
     bridging strict 1-char gaps between independent multi-char chunks that also pass
     Bloomfield 3-char free-recombination emerge distributionally (zero particle lists).
  3. Mutual Subsumption Dependency (`_is_dependent_fragment`) + Autonomous Cut Pruning:
     bound fragments (e.g., 'りん'/'んご' inside 'りんご') cannot become WORD; orphan
     fragments sliced by an internal connector hit (e.g., 'たか|は|し') are restored
     to intact autonomous spans.
  4. Unified MDL Viterbi-EM + Bidirectional Meaning Grounding (`G_exp`, `G_syn`) +
     Non-Forgetting `long_term_words` memory across the rolling 320-turn window.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import difflib
import math
from typing import Iterable


MAX_SUBSTR_ENTRIES = 50_000


def char_script(ch: str) -> str:
    """Innate Unicode codepoint script classifier (zero lexical/word knowledge)."""
    if not ch:
        return "OTHER"
    cp = ord(ch)
    if 0x3040 <= cp <= 0x309F:
        return "HIRA"
    if 0x30A0 <= cp <= 0x30FF or ch == "ー":
        return "KATA"
    if 0x4E00 <= cp <= 0x9FFF:
        return "KANJI"
    if ("0" <= ch <= "9") or ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "ALNUM"
    return "OTHER"


def _entropy_from_counts(cnts: Counter[str], *, exclude: str = "") -> float:
    tot = sum(c for k, c in cnts.items() if k != exclude and c > 0)
    if tot <= 0:
        return 0.0
    h = 0.0
    for k, c in cnts.items():
        if k == exclude or c <= 0:
            continue
        p = c / tot
        h -= p * math.log2(p)
    return h


def _strip_punct(text: str) -> str:
    return "".join(ch for ch in text.strip() if ch not in "。、！？!? 　\t\n")


@dataclass
class SubstringStats:
    count: int = 0
    last_turn: int = 0
    bos_count: int = 0
    eos_count: int = 0
    left_chars: Counter[str] = field(default_factory=Counter)
    right_chars: Counter[str] = field(default_factory=Counter)
    contexts: set[tuple[str, str]] = field(default_factory=set)
    exp_turns: int = 0
    exp_events: Counter[tuple[str, int]] = field(default_factory=Counter)
    slot_hits: int = 0
    anchor_hits: int = 0
    status: str = "FRAGMENT"  # FRAGMENT | CANDIDATE | WORD


@dataclass
class SegmenterConfig:
    l_max: int = 12
    n_cand: int = 2
    n_word: int = 3
    theta_h: float = 0.85
    tau_ctx: float = 0.55
    tau_dep: float = 0.72
    coh_th: float = 0.72
    gap_rate_th: float = 0.11
    conn_freq_rate: float = 0.09
    lambda_token: float = 1.25
    frag_penalty: float = 3.50
    nonfunc_1c_scale: float = 0.90
    beta_exp: float = 2.60
    beta_syn: float = 0.45
    script_boundary_bonus: float = 0.75
    em_iters: int = 3
    em_refresh_interval: int = 40
    prune_age_turns: int = 200
    max_entries: int = MAX_SUBSTR_ENTRIES


class StatisticalSegmenter:
    """Zero-prior statistical & meaning-grounded segmenter using differential MDL Viterbi-EM."""

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.cfg = config if config is not None else SegmenterConfig()
        self.turn_count: int = 0
        self.total_chars: int = 0
        self.total_exp_turns: int = 0
        self.char_counts: Counter[str] = Counter()
        self.global_exp_events: Counter[tuple[str, int]] = Counter()
        self.substrs: dict[str, SubstringStats] = {}
        self.left3_chars: dict[str, Counter[str]] = {}
        self.right3_chars: dict[str, Counter[str]] = {}
        self.long_term_words: set[str] = set()
        self.words: set[str] = set()
        self.candidates: set[str] = set()
        self._connectors: set[str] = set()
        self._recent_utterances: list[str] = []
        self._em_vocab: dict[str, float] = {}
        self._em_dirty: bool = False

    def _prune_if_needed(self) -> None:
        if len(self.substrs) < self.cfg.max_entries:
            return
        cutoff = self.turn_count - self.cfg.prune_age_turns
        to_del = [
            s
            for s, st in self.substrs.items()
            if s not in self.long_term_words and st.status == "FRAGMENT" and st.count <= 1 and st.last_turn < cutoff
        ]
        for s in to_del:
            del self.substrs[s]
        if len(self.substrs) >= self.cfg.max_entries:
            victims = sorted(
                (st.count, st.last_turn, s)
                for s, st in self.substrs.items()
                if s not in self.long_term_words and st.status != "WORD"
            )
            drop_n = len(self.substrs) - int(0.85 * self.cfg.max_entries)
            for _, _, s in victims[: max(0, drop_n)]:
                del self.substrs[s]

    def _cnt(self, w: str) -> int:
        st = self.substrs.get(w)
        if st is not None:
            return st.count
        return self.char_counts.get(w, 0) if len(w) == 1 else 0

    def _bos_rate(self, w: str) -> float:
        st = self.substrs.get(w)
        return (st.bos_count / max(1, st.count)) if st is not None else 0.0

    def _eos_rate(self, w: str) -> float:
        st = self.substrs.get(w)
        return (st.eos_count / max(1, st.count)) if st is not None else 0.0

    def _bigram_cohesion(self, a: str, b: str) -> float:
        ca, cb = self._cnt(a), self._cnt(b)
        if ca < 2 or cb < 2:
            return 0.0
        return self._cnt(a + b) / math.sqrt(ca * cb)

    def _is_bonded(self, s: str, pos: int) -> bool:
        """True if cutting at `pos` slices inside a tightly bonded morpheme."""
        n = len(s)
        if pos <= 0 or pos >= n:
            return False
        a, b = s[pos - 1], s[pos]
        if a == b:
            return True
        if char_script(a) != char_script(b):
            return self._bigram_cohesion(a, b) >= 0.85
        if self._bigram_cohesion(a, b) >= self.cfg.coh_th:
            return True
        if pos + 2 <= n:
            sub3 = s[pos - 1 : pos + 2]
            c3 = self._cnt(sub3)
            c2r = self._cnt(s[pos : pos + 2])
            st3 = self.substrs.get(sub3)
            if c3 >= 2 and c2r >= 2 and (c3 / c2r) >= 0.80 and st3 is not None and st3.left_chars.get("<BOS>", 0) > 0:
                return True
        if pos >= 2:
            sub3 = s[pos - 2 : pos + 1]
            c3 = self._cnt(sub3)
            c2l = self._cnt(s[pos - 2 : pos])
            st3 = self.substrs.get(sub3)
            if c3 >= 2 and c2l >= 2 and (c3 / c2l) >= 0.80 and st3 is not None and st3.right_chars.get("<EOS>", 0) > 0:
                return True
        return False

    def _compute_char_freedom(self) -> tuple[Counter[str], Counter[str], Counter[str]]:
        """Compute left/right Bloomfield combinability counts over stored utterances / substrings."""
        free_l: Counter[str] = Counter()
        free_r: Counter[str] = Counter()
        tot_hits: Counter[str] = Counter()
        for s in self._recent_utterances:
            n = len(s)
            for i, ch in enumerate(s):
                tot_hits[ch] += 1
                if (
                    i == 0
                    or (i >= 2 and self._cnt(s[i - 2 : i]) > self._cnt(s[i - 2 : i + 1]))
                    or (i == 1 and self._cnt(s[0]) > self._cnt(s[0:2]))
                ):
                    free_l[ch] += 1
                if (
                    i == n - 1
                    or (i + 3 <= n and self._cnt(s[i + 1 : i + 3]) > self._cnt(s[i : i + 3]))
                    or (i + 2 == n and self._cnt(s[i + 1]) > self._cnt(s[i : i + 2]))
                ):
                    free_r[ch] += 1
        return free_l, free_r, tot_hits

    def _is_productive_boundary_char(self, ch: str) -> bool:
        """True if `ch` is an emergent 1-char distributional functional connector."""
        return len(ch) == 1 and ch in self._connectors

    def _is_bloomfield_free(
        self,
        ch: str,
        cnt_rec: Counter[str],
        n_recent: int,
        free_l: Counter[str],
        free_r: Counter[str],
        tot_hits: Counter[str],
        *,
        high_purity_gap: bool = False,
    ) -> bool:
        """Pure information-theoretic & combinability test for emergent 1-char connectors."""
        if len(ch) != 1:
            return False
        st = self.substrs.get(ch)
        if st is None:
            return False
        c = st.count
        if c < max(4, self.cfg.n_word):
            return False
        if self._bos_rate(ch) >= 0.22 or self._eos_rate(ch) >= 0.22:
            return False
        lf = free_l[ch] / max(1, tot_hits[ch])
        rf = free_r[ch] / max(1, tot_hits[ch])
        if min(lf, rf) < self.cfg.tau_ctx:
            hl3 = _entropy_from_counts(self.left3_chars.get(ch, Counter()), exclude="<BOS>")
            hr3 = _entropy_from_counts(self.right3_chars.get(ch, Counter()), exclude="<EOS>")
            if not (hl3 >= 2.8 and hr3 >= 2.8):
                return False
        hl3 = _entropy_from_counts(self.left3_chars.get(ch, Counter()), exclude="<BOS>")
        hr3 = _entropy_from_counts(self.right3_chars.get(ch, Counter()), exclude="<EOS>")
        if high_purity_gap:
            # Allows genuine high-purity gap markers in low-vocabulary settings without relying on fixed n_u tiers
            return min(hl3, hr3) >= 1.0 and min(lf, rf) >= max(0.65, self.cfg.tau_ctx)
        min_rec = max(self.cfg.n_word, int(self.cfg.conn_freq_rate * n_recent))
        if cnt_rec[ch] < min_rec:
            return False
        return hl3 >= (2.55 * self.cfg.theta_h) and hr3 >= (2.35 * self.cfg.theta_h)

    def _is_dependent_fragment(self, w: str, conns: set[str] | None = None) -> bool:
        """True if `w` (len>=2) is bound inside a fixed host char that is neither a connector nor a productive affix."""
        if len(w) <= 1 or len(w) > self.cfg.l_max:
            return False
        st = self.substrs.get(w)
        if st is None or st.count <= 0:
            return False
        c = st.count
        active_conns = conns if conns is not None else self._connectors

        real_l = [(ch, v) for ch, v in st.left_chars.items() if ch != "<BOS>" and v > 0]
        if real_l:
            ch, mc = max(real_l, key=lambda kv: kv[1])
            if (mc / c) >= self.cfg.tau_dep and ch not in active_conns:
                st_ch = self.substrs.get(ch)
                hr_ch = _entropy_from_counts(st_ch.right_chars, exclude="<EOS>") if st_ch is not None else 0.0
                if not (hr_ch >= 2.0 and self._cnt(ch + w[0]) / max(1, self._cnt(ch)) < 0.50):
                    return True

        real_r = [(ch, v) for ch, v in st.right_chars.items() if ch != "<EOS>" and v > 0]
        if real_r:
            ch, mc = max(real_r, key=lambda kv: kv[1])
            if (mc / c) >= self.cfg.tau_dep and ch not in active_conns:
                st_ch = self.substrs.get(ch)
                hl_ch = _entropy_from_counts(st_ch.left_chars, exclude="<BOS>") if st_ch is not None else 0.0
                if not (hl_ch >= 2.0 and self._cnt(w[-1] + ch) / max(1, self._cnt(ch)) < 0.50):
                    return True

        return False

    def meaning_scores(self, w: str) -> tuple[float, float]:
        """Return `(G_exp, G_syn)`: cross-situational experiential IG + syntactic slot/anchor utility."""
        st = self.substrs.get(w)
        if st is None or self._is_dependent_fragment(w):
            return 0.0, 0.0

        g_exp = 0.0
        if st.exp_turns >= 2 and self.total_exp_turns >= 4 and st.exp_events:
            max_ig = 0.0
            for (ev, pol), c_we in st.exp_events.items():
                if c_we <= 0:
                    continue
                p_ew = (c_we + 0.5) / (st.exp_turns + 1.0)
                p_e = (self.global_exp_events.get((ev, pol), 0) + 0.5) / (self.total_exp_turns + 1.0)
                if p_ew > p_e and p_e > 0.0:
                    ig = p_ew * math.log2(p_ew / p_e)
                    if ig > max_ig:
                        max_ig = ig
            g_exp = max_ig * (st.exp_turns / (st.exp_turns + 2.0))

        g_syn = math.log1p(st.slot_hits + st.anchor_hits) if (st.slot_hits + st.anchor_hits) > 0 else 0.0
        return g_exp, g_syn

    def observe_meaning_grounding(
        self,
        text: str,
        pos_events: Iterable[str],
        neg_events: Iterable[str],
    ) -> None:
        """Top-down feedback from experiential Channel-2 events to candidate character spans."""
        clean = _strip_punct(text)
        ev_pairs = [(str(e), 1) for e in pos_events] + [(str(e), -1) for e in neg_events]
        if not clean or not ev_pairs:
            return
        self.total_exp_turns += 1
        uniq_ev = set(ev_pairs)
        for ep in uniq_ev:
            self.global_exp_events[ep] += 1

        n = len(clean)
        seen_subs: set[str] = set()
        for i in range(n):
            max_j = min(n, i + self.cfg.l_max)
            for j in range(i + 1, max_j + 1):
                seen_subs.add(clean[i:j])

        for sub in seen_subs:
            st = self.substrs.get(sub)
            if st is None:
                self._prune_if_needed()
                st = SubstringStats()
                self.substrs[sub] = st
            st.exp_turns += 1
            for ep in uniq_ev:
                st.exp_events[ep] += 1
        self._em_dirty = True

    def observe_syntax_feedback(self, slot_tokens: Iterable[str], anchor_tokens: Iterable[str]) -> None:
        """Top-down feedback from learned grammar constructions reinforcing syntactic roles."""
        for tk in slot_tokens:
            st = self.substrs.get(tk)
            if st is not None:
                st.slot_hits += 1
                self._em_dirty = True
        for tk in anchor_tokens:
            st = self.substrs.get(tk)
            if st is not None:
                st.anchor_hits += 1
                self._em_dirty = True

    def _vote_boundaries(
        self,
        s: str,
        uid_self: int,
        conns: set[str],
        recent: list[str],
        ch_idx: dict[str, list[int]],
    ) -> list[float]:
        """Differential `SequenceMatcher` boundary voting respecting bigram cohesion."""
        n = len(s)
        votes = [0.0] * (n + 1)
        if n <= 1 or not recent:
            return votes

        nbr: Counter[int] = Counter()
        for ch in sorted(set(s)):  # fixed order: Counter ties below must not depend on PYTHONHASHSEED
            post = ch_idx.get(ch)
            if not post:
                continue
            step = max(1, len(post) // 40)
            for uid in post[::step][:40]:
                if uid != uid_self:
                    nbr[uid] += 1

        ranked = [uid for uid, _ in nbr.most_common(120)]
        picked = list(ranked[:18])
        seen = set(picked)
        step_all = max(1, len(recent) // 24)
        for uid in range(0, len(recent), step_all):
            if uid != uid_self and uid not in seen:
                picked.append(uid)
                seen.add(uid)
            if len(picked) >= 40:
                break

        for uid in picked:
            other = recent[uid]
            sm = difflib.SequenceMatcher(None, s, other, autojunk=False)
            blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
            if sum(b.size for b in blocks) >= min(n, len(other)):
                continue
            for b in blocks:
                seg = s[b.a : b.a + b.size]
                if b.size == 1:
                    if seg not in conns or b.a == 0 or b.a + 1 == n:
                        continue
                w = 1.6 if b.size == 1 else (1.8 + 0.3 * min(4, b.size))
                if 0 < b.a < n and not self._is_bonded(s, b.a):
                    votes[b.a] += w
                if 0 < b.a + b.size < n and not self._is_bonded(s, b.a + b.size):
                    votes[b.a + b.size] += w

        if conns:
            mx_v = max(votes[1:n]) if n > 1 else 1.0
            cw = max(4.0, 0.45 * mx_v)
            for pos in range(1, n - 1):
                if s[pos] in conns and not self._is_bonded(s, pos) and not self._is_bonded(s, pos + 1):
                    votes[pos] += cw
                    votes[pos + 1] += cw
        return votes

    def _prune_dependent_cuts(
        self,
        s: str,
        cuts: list[int],
        votes: list[float],
        conns: set[str],
        *,
        vocab: dict[str, float] | None = None,
    ) -> list[int]:
        """Eliminate cuts that create orphan 1-char non-connectors or dependent fragments."""
        cuts = list(cuts)
        changed = True
        while changed and len(cuts) > 2:
            changed = False
            for k in range(len(cuts) - 1):
                a, b = cuts[k], cuts[k + 1]
                tok = s[a:b]
                is_orphan_1c = len(tok) == 1 and tok not in conns
                bad_frag = is_orphan_1c or (len(tok) >= 2 and self._is_dependent_fragment(tok, conns))
                if not bad_frag:
                    continue
                left_c = a if k > 0 else None
                right_c = b if k + 1 < len(cuts) - 1 else None
                l_prev = s[cuts[k - 1] : a] if left_c is not None else ""
                r_next = s[b : cuts[k + 2]] if right_c is not None else ""
                if is_orphan_1c:
                    if left_c is not None and l_prev in conns and k >= 2:
                        merged_l = s[cuts[k - 2] : b]
                        if (
                            len(merged_l) <= 6
                            and self._cnt(merged_l) >= self.cfg.n_word
                            and not self._is_dependent_fragment(merged_l, conns)
                        ):
                            cuts.remove(a)
                            cuts.remove(cuts[k - 1])
                            changed = True
                            break
                    if right_c is not None and r_next in conns and k + 2 < len(cuts) - 1:
                        merged_r = s[a : cuts[k + 3]]
                        if (
                            len(merged_r) <= 6
                            and self._cnt(merged_r) >= self.cfg.n_word
                            and not self._is_dependent_fragment(merged_r, conns)
                        ):
                            cuts.remove(cuts[k + 2])
                            cuts.remove(b)
                            changed = True
                            break
                # Protect verified autonomous neighbors from absorbing unbonded remainder tails
                def _protected_neighbor(nbr: str) -> bool:
                    if not nbr or nbr in conns or len(nbr) < 2:
                        return False
                    g_e, _ = self.meaning_scores(nbr)
                    in_voc = (nbr in self.words) or (vocab is not None and vocab.get(nbr, 0.0) >= self.cfg.n_cand)
                    return (not self._is_dependent_fragment(nbr, conns)) and (g_e >= 0.35 or in_voc) and len(tok) >= 2

                can_l = left_c is not None and l_prev not in conns and not _protected_neighbor(l_prev)
                can_r = right_c is not None and r_next not in conns and not _protected_neighbor(r_next)
                if can_l and can_r:
                    drop_pos = left_c if votes[left_c] <= votes[right_c] else right_c
                elif can_l:
                    drop_pos = left_c
                elif can_r:
                    drop_pos = right_c
                else:
                    continue
                cuts.remove(drop_pos)
                changed = True
                break
        return cuts

    def _decode_one(
        self,
        s: str,
        votes: list[float],
        vocab: dict[str, float],
        log_tot: float,
        conns: set[str],
        *,
        merge_loose_oov: bool = False,
    ) -> list[str]:
        n = len(s)
        if n == 0:
            return []
        mx = max(votes[1:n]) if n > 1 else 1.0
        nv = [x / max(1.0, mx) for x in votes]
        nf_pen = self.cfg.nonfunc_1c_scale * log_tot
        max_span = min(9, self.cfg.l_max)

        dp = [-1e18] * (n + 1)
        bk = [0] * (n + 1)
        dp[0] = 0.0

        for j in range(1, n + 1):
            for L in range(1, min(max_span, j) + 1):
                i = j - L
                w = s[i:j]
                val = vocab.get(w, 0.0)
                if val > 0.0:
                    g_exp, g_syn = self.meaning_scores(w)
                    is_dep = L >= 2 and self._is_dependent_fragment(w, conns)
                    lp = (
                        math.log(val)
                        - log_tot
                        + (self.cfg.beta_exp * g_exp)
                        + (self.cfg.beta_syn * g_syn)
                        - (nf_pen if (L == 1 and w not in conns and g_exp < 0.35 and w not in self.long_term_words) else 0.0)
                        - (self.cfg.frag_penalty if is_dep else 0.0)
                    )
                elif L == 1:
                    lp = math.log(0.05) - log_tot - nf_pen - 2.0
                    is_dep = False
                else:
                    continue

                bond_pen = (3.5 if (i > 0 and self._is_bonded(s, i)) else 0.0) + (
                    3.5 if (j < n and self._is_bonded(s, j)) else 0.0
                )
                strad = sum(0.80 * log_tot * nv[k] for k in range(i + 1, j) if nv[k] >= 0.22)
                edge_conn = L >= 2 and (
                    (i > 0 and w[0] in conns and not self._is_bonded(s, i) and not self._is_bonded(s, i + 1))
                    or (j < n and w[-1] in conns and not self._is_bonded(s, j - 1) and not self._is_bonded(s, j))
                )
                if L >= 2 and val >= 2.0 and not is_dep and not edge_conn:
                    strad *= 0.35

                sc = dp[i] + lp - bond_pen + (0.65 * log_tot * nv[j] if j < n else 0.0) - strad
                if j < n and char_script(s[j - 1]) != char_script(s[j]) and not self._is_bonded(s, j):
                    sc += self.cfg.script_boundary_bonus
                if sc > dp[j]:
                    dp[j] = sc
                    bk[j] = i

        pcs: list[str] = []
        idx = n
        while idx > 0:
            pcs.append(s[bk[idx] : idx])
            idx = bk[idx]
        pcs.reverse()

        cuts = [0]
        for p in pcs:
            cuts.append(cuts[-1] + len(p))
        cuts = self._prune_dependent_cuts(s, cuts, votes, conns, vocab=vocab)
        out = [s[cuts[k] : cuts[k + 1]] for k in range(len(cuts) - 1)]

        if not merge_loose_oov:
            return out

        merged: list[str] = []
        buf = ""
        buf_scr = ""
        for p in out:
            if len(p) == 1 and p not in conns and p not in self.words:
                scr = char_script(p)
                if buf and scr == buf_scr:
                    buf += p
                else:
                    if buf:
                        merged.append(buf)
                    buf = p
                    buf_scr = scr
            else:
                if buf:
                    merged.append(buf)
                    buf = ""
                    buf_scr = ""
                merged.append(p)
        if buf:
            merged.append(buf)
        return merged

    def _run_em_refresh(self) -> None:
        """Unified differential-alignment + emergent-connector + MDL Viterbi-EM refresh."""
        recent = self._recent_utterances
        if not recent or self.turn_count <= 1:
            self._em_dirty = False
            return

        n_rec = len(recent)
        cnt_rec: Counter[str] = Counter()
        ch_idx: dict[str, list[int]] = defaultdict(list)
        for uid, s in enumerate(recent):
            for ch in s:
                cnt_rec[ch] += 1
            for ch in set(s):
                ch_idx[ch].append(uid)

        free_l, free_r, tot_hits = self._compute_char_freedom()

        # Pass 1: Strict multi-char differential alignment -> emergent 1-char functional gaps
        gap_ctx: dict[str, set[tuple[str, str]]] = defaultdict(set)
        gap_occ: Counter[str] = Counter()
        for uid, s in enumerate(recent):
            n = len(s)
            v = self._vote_boundaries(s, uid, set(), recent, ch_idx)
            mx = max(v[1:n]) if n > 1 else 1.0
            thr = max(2.5, 0.22 * mx)
            cuts = [0] + [i for i in range(1, n) if v[i] >= thr] + [n]
            pcs = [s[cuts[k] : cuts[k + 1]] for k in range(len(cuts) - 1)]
            for k in range(1, len(pcs) - 1):
                if len(pcs[k]) == 1 and len(pcs[k - 1]) >= 2 and len(pcs[k + 1]) >= 2:
                    gap_ctx[pcs[k]].add((pcs[k - 1][-2:], pcs[k + 1][:2]))
                    gap_occ[pcs[k]] += 1

        min_pairs = max(self.cfg.n_word, int(0.015 * n_rec))
        conns: set[str] = {
            ch
            for ch, pairs in gap_ctx.items()
            if (
                len(pairs) >= min_pairs
                and (gap_occ[ch] / max(1, cnt_rec[ch])) >= self.cfg.gap_rate_th
                and self._is_bloomfield_free(ch, cnt_rec, n_rec, free_l, free_r, tot_hits)
            )
            or (
                len(pairs) >= 2
                and (gap_occ[ch] / max(1, cnt_rec[ch])) >= 0.45
                and self._is_bloomfield_free(ch, cnt_rec, n_rec, free_l, free_r, tot_hits, high_purity_gap=True)
            )
        }

        # Pass 1b: adjacent connectors (e.g. 'の'+'は')
        gap_ctx2: dict[str, set[tuple[str, str]]] = defaultdict(set)
        gap_occ2: Counter[str] = Counter()
        for uid, s in enumerate(recent):
            n = len(s)
            v = self._vote_boundaries(s, uid, conns, recent, ch_idx)
            mx = max(v[1:n]) if n > 1 else 1.0
            thr = max(2.5, 0.22 * mx)
            cuts = [0] + [i for i in range(1, n) if v[i] >= thr] + [n]
            pcs = [s[cuts[k] : cuts[k + 1]] for k in range(len(cuts) - 1)]
            for k in range(1, len(pcs) - 1):
                if (
                    len(pcs[k]) == 1
                    and (len(pcs[k - 1]) >= 2 or pcs[k - 1] in conns)
                    and (len(pcs[k + 1]) >= 2 or pcs[k + 1] in conns)
                ):
                    gap_ctx2[pcs[k]].add((pcs[k - 1][-2:], pcs[k + 1][:2]))
                    gap_occ2[pcs[k]] += 1

        conns |= {
            ch
            for ch, pairs in gap_ctx2.items()
            if (
                len(pairs) >= min_pairs
                and (gap_occ2[ch] / max(1, cnt_rec[ch])) >= self.cfg.gap_rate_th
                and self._is_bloomfield_free(ch, cnt_rec, n_rec, free_l, free_r, tot_hits)
            )
            or (
                len(pairs) >= 2
                and (gap_occ2[ch] / max(1, cnt_rec[ch])) >= 0.45
                and self._is_bloomfield_free(ch, cnt_rec, n_rec, free_l, free_r, tot_hits, high_purity_gap=True)
            )
        }
        self._connectors = conns

        # Pass 2: Final boundary votes + autonomous cut pruning + initial lexicon
        seg_counts: Counter[str] = Counter()
        v_cache: dict[int, list[float]] = {}
        recent_corpus = "\n".join(recent)
        for uid, s in enumerate(recent):
            n = len(s)
            v = self._vote_boundaries(s, uid, conns, recent, ch_idx)
            v_cache[uid] = v
            mx = max(v[1:n]) if n > 1 else 1.0
            thr = max(2.5, 0.22 * mx)
            raw_cuts = [0] + [i for i in range(1, n) if v[i] >= thr] + [n]
            cuts = self._prune_dependent_cuts(s, raw_cuts, v, conns)
            for k in range(len(cuts) - 1):
                seg_counts[s[cuts[k] : cuts[k + 1]]] += 1

        vocab: dict[str, float] = {}
        for w, c in seg_counts.items():
            if len(w) == 1:
                g_exp, _ = self.meaning_scores(w)
                vocab[w] = float(c) if (w in conns or g_exp >= 0.35 or w in self.long_term_words) else 0.05
            else:
                st = self.substrs.get(w)
                n_ctx = len(st.contexts) if st is not None else 0
                is_whole_utt = st is not None and len(st.contexts) == 1 and ("<BOS>", "<EOS>") in st.contexts
                g_e_w, _ = self.meaning_scores(w)
                if not self._is_dependent_fragment(w, conns) and not is_whole_utt and (
                    (w in self.long_term_words and w not in recent_corpus)
                    or (c >= self.cfg.n_cand and (n_ctx >= self.cfg.n_cand or g_e_w >= 0.40))
                ):
                    vocab[w] = float(c)

        # Preserve previously learned non-dependent words ONLY when they have scrolled outside recent window
        for w in self.long_term_words:
            if w not in recent_corpus and not self._is_dependent_fragment(w, conns):
                st_w = self.substrs.get(w)
                prior = 0.35 * min(50, st_w.count if st_w is not None else self.cfg.n_word)
                vocab[w] = max(vocab.get(w, 0.0), prior)

        for ch, c_ch in self.char_counts.items():
            if ch not in vocab and c_ch > 0:
                vocab[ch] = 0.05

        last_em_cnt: Counter[str] = Counter()
        for _ in range(self.cfg.em_iters):
            tot = sum(vocab.values()) + 1.0
            log_tot = math.log(tot)
            new_c: Counter[str] = Counter()
            for uid, s in enumerate(recent):
                for p in self._decode_one(s, v_cache[uid], vocab, log_tot, conns, merge_loose_oov=False):
                    new_c[p] += 1
            last_em_cnt = new_c
            next_vocab: dict[str, float] = {}
            for w, c in new_c.items():
                if len(w) == 1:
                    if w in conns or w in self.long_term_words:
                        next_vocab[w] = float(c)
                else:
                    st_w = self.substrs.get(w)
                    n_ctx = len(st_w.contexts) if st_w is not None else 0
                    is_whole_utt = st_w is not None and len(st_w.contexts) == 1 and ("<BOS>", "<EOS>") in st_w.contexts
                    g_e_w, _ = self.meaning_scores(w)
                    if (
                        c >= self.cfg.n_cand
                        and not self._is_dependent_fragment(w, conns)
                        and not is_whole_utt
                        and (n_ctx >= self.cfg.n_cand or g_e_w >= 0.40)
                    ):
                        next_vocab[w] = float(c)
            for w in self.long_term_words:
                if w not in recent_corpus and not self._is_dependent_fragment(w, conns):
                    st_w = self.substrs.get(w)
                    prior = 0.35 * min(50, st_w.count if st_w is not None else self.cfg.n_word)
                    next_vocab[w] = max(next_vocab.get(w, 0.0), prior)
            for ch, c_ch in self.char_counts.items():
                if ch not in next_vocab and c_ch > 0:
                    next_vocab[ch] = 0.05
            vocab = next_vocab

        self._em_vocab = vocab
        self._em_dirty = False

        # Re-evaluate FRAGMENT / CANDIDATE / WORD (retain absent long-term words; drop re-split compounds)
        new_ltw: set[str] = set()
        new_words: set[str] = set()
        new_cands: set[str] = set()

        for w, st in self.substrs.items():
            if self._is_dependent_fragment(w, conns):
                st.status = "FRAGMENT"
                continue
            em_c = last_em_cnt.get(w, 0)
            g_exp, g_syn = self.meaning_scores(w)
            has_meaning = (g_exp >= 0.35) or (g_syn > 0.0)
            was_ltw = w in self.long_term_words
            absent_recent = w not in recent_corpus

            if len(w) == 1:
                func_ok = (w in conns) or (g_exp >= 0.35) or (st.anchor_hits >= 2)
                if func_ok and st.count >= self.cfg.n_word and (em_c >= 1 or (was_ltw and absent_recent)):
                    st.status = "WORD"
                    new_words.add(w)
                    new_ltw.add(w)
                elif func_ok and st.count >= self.cfg.n_cand:
                    st.status = "CANDIDATE"
                    new_cands.add(w)
                else:
                    st.status = "FRAGMENT"
            else:
                n_ctx = len(st.contexts)
                is_whole_utt = len(st.contexts) == 1 and ("<BOS>", "<EOS>") in st.contexts
                decoded_ok = (em_c >= 1) or (was_ltw and absent_recent)
                ctx_or_grounded = (n_ctx >= self.cfg.n_word) or (
                    em_c >= self.cfg.n_word and g_exp >= 0.40 and not is_whole_utt
                )
                word_support = st.count >= self.cfg.n_word and ctx_or_grounded and decoded_ok
                if word_support or (was_ltw and absent_recent and st.count >= self.cfg.n_word):
                    st.status = "WORD"
                    new_words.add(w)
                    new_ltw.add(w)
                elif (st.count >= self.cfg.n_cand and n_ctx >= self.cfg.n_cand) or (g_exp >= 0.40 and st.count >= 2):
                    st.status = "CANDIDATE"
                    new_cands.add(w)
                else:
                    st.status = "FRAGMENT"

        self.long_term_words = new_ltw
        self.words = new_words
        self.candidates = new_cands

    def observe_utterance(self, text: str) -> list[str]:
        """Ingest one unsegmented utterance, update counts, and return current segmentation."""
        clean = _strip_punct(text)
        self.turn_count += 1
        if not clean:
            return []

        self.total_chars += len(clean)
        n = len(clean)
        for i, ch in enumerate(clean):
            self.char_counts[ch] += 1
            l3 = clean[max(0, i - 3) : i] if i > 0 else "<BOS>"
            r3 = clean[i + 1 : min(n, i + 4)] if i + 1 < n else "<EOS>"
            self.left3_chars.setdefault(ch, Counter())[l3] += 1
            self.right3_chars.setdefault(ch, Counter())[r3] += 1

        for i in range(n):
            max_j = min(n, i + self.cfg.l_max)
            for j in range(i + 1, max_j + 1):
                sub = clean[i:j]
                l_ch = clean[i - 1] if i > 0 else "<BOS>"
                r_ch = clean[j] if j < n else "<EOS>"
                st = self.substrs.get(sub)
                if st is None:
                    self._prune_if_needed()
                    st = SubstringStats()
                    self.substrs[sub] = st
                st.count += 1
                st.last_turn = self.turn_count
                if i == 0:
                    st.bos_count += 1
                if j == n:
                    st.eos_count += 1
                st.left_chars[l_ch] += 1
                st.right_chars[r_ch] += 1
                st.contexts.add((l_ch, r_ch))

        self._recent_utterances.append(clean)
        if len(self._recent_utterances) > 320:
            self._recent_utterances = self._recent_utterances[-320:]
        self._em_dirty = True

        if (self.turn_count >= 2 and self.turn_count <= 20 and self.turn_count % 4 == 0) or (
            self.turn_count >= 2 and (self.turn_count % self.cfg.em_refresh_interval == 0)
        ):
            self._run_em_refresh()

        return self.segment(clean, allow_refresh=False)

    def segment(self, text: str, *, allow_refresh: bool = True) -> list[str]:
        """Decode unsegmented string using differential boundary votes + unified MDL Viterbi."""
        clean = _strip_punct(text)
        n = len(clean)
        if n == 0:
            return []
        if allow_refresh and self._em_dirty and self.turn_count >= 2:
            self._run_em_refresh()

        if not self._em_vocab:
            return list(clean)

        recent = self._recent_utterances
        ch_idx: dict[str, list[int]] = defaultdict(list)
        for uid, s in enumerate(recent):
            for ch in set(s):
                ch_idx[ch].append(uid)

        votes = self._vote_boundaries(clean, -1, self._connectors, recent, ch_idx)
        tot = sum(self._em_vocab.values()) + 1.0
        log_tot = math.log(tot)
        return self._decode_one(clean, votes, self._em_vocab, log_tot, self._connectors, merge_loose_oov=True)

    def export_state(self) -> dict:
        if self._em_dirty and self.turn_count > 1:
            self._run_em_refresh()
        return {
            "turn_count": self.turn_count,
            "total_chars": self.total_chars,
            "total_exp_turns": self.total_exp_turns,
            "char_counts": dict(self.char_counts),
            "global_exp_events": [[ev, pol, c] for (ev, pol), c in sorted(self.global_exp_events.items())],
            "left3_chars": {ch: dict(cnts) for ch, cnts in self.left3_chars.items()},
            "right3_chars": {ch: dict(cnts) for ch, cnts in self.right3_chars.items()},
            "connectors": sorted(self._connectors),
            "long_term_words": sorted(self.long_term_words),
            "words": sorted(self.words),
            "candidates": sorted(self.candidates),
            "recent_utterances": list(self._recent_utterances),
            "em_vocab": dict(self._em_vocab),
            "substrs": {
                s: {
                    "count": st.count,
                    "last_turn": st.last_turn,
                    "bos_count": st.bos_count,
                    "eos_count": st.eos_count,
                    "left_chars": dict(st.left_chars),
                    "right_chars": dict(st.right_chars),
                    "contexts": [list(c) for c in sorted(st.contexts)],
                    "exp_turns": st.exp_turns,
                    "exp_events": [[ev, pol, c] for (ev, pol), c in sorted(st.exp_events.items())],
                    "slot_hits": st.slot_hits,
                    "anchor_hits": st.anchor_hits,
                    "status": st.status,
                }
                for s, st in self.substrs.items()
            },
        }

    @classmethod
    def from_state(cls, state: dict, config: SegmenterConfig | None = None) -> StatisticalSegmenter:
        seg = cls(config=config)
        seg.turn_count = int(state["turn_count"])
        seg.total_chars = int(state["total_chars"])
        seg.total_exp_turns = int(state.get("total_exp_turns", 0))
        seg.char_counts = Counter(state["char_counts"])
        for ev, pol, c in state.get("global_exp_events", []):
            seg.global_exp_events[(str(ev), int(pol))] = int(c)
        seg.left3_chars = {ch: Counter(cnts) for ch, cnts in state.get("left3_chars", {}).items()}
        seg.right3_chars = {ch: Counter(cnts) for ch, cnts in state.get("right3_chars", {}).items()}
        seg._connectors = set(state.get("connectors", []))
        seg.long_term_words = set(state.get("long_term_words", state.get("words", [])))
        seg.words = set(state["words"])
        seg.candidates = set(state["candidates"])
        seg._recent_utterances = list(state.get("recent_utterances", []))
        seg._em_vocab = {k: float(v) for k, v in state.get("em_vocab", {}).items()}
        seg._em_dirty = False
        for s, raw in state["substrs"].items():
            exp_ev: Counter[tuple[str, int]] = Counter()
            for ev, pol, c in raw.get("exp_events", []):
                exp_ev[(str(ev), int(pol))] = int(c)
            seg.substrs[s] = SubstringStats(
                count=int(raw["count"]),
                last_turn=int(raw["last_turn"]),
                bos_count=int(raw.get("bos_count", raw["left_chars"].get("<BOS>", 0))),
                eos_count=int(raw.get("eos_count", raw["right_chars"].get("<EOS>", 0))),
                left_chars=Counter(raw["left_chars"]),
                right_chars=Counter(raw["right_chars"]),
                contexts={tuple(c) for c in raw["contexts"]},  # type: ignore[misc]
                exp_turns=int(raw.get("exp_turns", 0)),
                exp_events=exp_ev,
                slot_hits=int(raw.get("slot_hits", 0)),
                anchor_hits=int(raw.get("anchor_hits", 0)),
                status=str(raw["status"]),
            )
        return seg


# ==============================================================================
# Simple Baselines Required by Design Doc v2.0 §4.2
# ==============================================================================
class NaiveNgramSegmenter:
    """Baseline 1: greedy longest match over top raw frequent 2..5 char substrings (no LBE/PMI)."""

    def __init__(self, min_freq: int = 3) -> None:
        self.min_freq = min_freq
        self.counts: Counter[str] = Counter()

    def observe_utterance(self, text: str) -> None:
        c = _strip_punct(text)
        for i in range(len(c)):
            for L in range(2, min(6, len(c) - i + 1)):
                self.counts[c[i : i + L]] += 1

    def segment(self, text: str) -> list[str]:
        c = _strip_punct(text)
        out: list[str] = []
        i = 0
        while i < len(c):
            best = c[i : i + 1]
            for L in range(min(5, len(c) - i), 1, -1):
                sub = c[i : i + L]
                if self.counts[sub] >= self.min_freq:
                    best = sub
                    break
            out.append(best)
            i += len(best)
        return out


class RawBranchingEntropySegmenter:
    """Baseline 2: cuts purely wherever prefix RBE >= threshold (no EM, no alignment)."""

    def __init__(self, rbe_thresh: float = 1.6) -> None:
        self.rbe_thresh = rbe_thresh
        self.right_counts: dict[str, Counter[str]] = {}

    def observe_utterance(self, text: str) -> None:
        c = _strip_punct(text)
        for i in range(len(c)):
            for j in range(i + 1, min(len(c), i + 7) + 1):
                sub = c[i:j]
                nxt = c[j] if j < len(c) else "<EOS>"
                self.right_counts.setdefault(sub, Counter())[nxt] += 1

    def segment(self, text: str) -> list[str]:
        c = _strip_punct(text)
        if not c:
            return []
        out: list[str] = []
        start = 0
        for end in range(1, len(c) + 1):
            sub = c[start:end]
            cnt = self.right_counts.get(sub)
            h = _entropy_from_counts(cnt) if cnt else 0.0
            if end == len(c) or h >= self.rbe_thresh:
                out.append(sub)
                start = end
        return out


def boundary_prf(pred_tokens_list: Iterable[list[str]], gold_tokens_list: Iterable[list[str]]) -> dict[str, float]:
    """Compute token-span Precision / Recall / F1 against canonical word boundaries."""
    tp = fp = fn = 0
    for pred, gold in zip(pred_tokens_list, gold_tokens_list):
        p_spans: set[tuple[int, int]] = set()
        pos = 0
        for tk in pred:
            p_spans.add((pos, pos + len(tk)))
            pos += len(tk)
        g_spans: set[tuple[int, int]] = set()
        pos = 0
        for tk in gold:
            g_spans.add((pos, pos + len(tk)))
            pos += len(tk)
        tp += len(p_spans & g_spans)
        fp += len(p_spans - g_spans)
        fn += len(g_spans - p_spans)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}
