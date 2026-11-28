"""Differential LCS Grammar Induction & Distributional Polarity Discovery (`baby_mind/grammar.py`).

Uses ONLY domain-agnostic structural alignment (Design Doc v2.0 §2.2.1 & §3.2):
- Inverted Token Index retrieving top-K=25 overlapping past utterances -> O(K) complexity (never O(N^2))
- Token-level Longest Common Subsequence (LCS) extracting fixed anchors + 1..3 variable slots [S0], [S1], [S2]
- Generalized slot-anchor fallback matching for unseen phrasing styles
- (2026-11-26) Polarity learning moved to `opposition_learner.py` (text only; the conflict-signal format was discarded)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class Construction:
    cid: str
    pattern: tuple[str, ...]   # concrete tokens interspersed with "<S0>", "<S1>", ...
    n_slots: int
    support_count: int = 1
    examples: list[tuple[str, ...]] = field(default_factory=list)  # slot values tuples

    def is_slot(self, idx: int) -> bool:
        return self.pattern[idx].startswith("<S") and self.pattern[idx].endswith(">")


@dataclass
class ParseMatch:
    construction_id: str | None
    slot_bindings: dict[int, list[str]]
    core_tokens: list[str]
    anchors: list[str]
    specificity: float


def _lcs_alignment(a: tuple[str, ...], b: tuple[str, ...]) -> list[tuple[int, int]]:
    """Return index pairs (i, j) forming longest common subsequence between a and b."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def _extract_construction_from_pair(
    a: tuple[str, ...],
    b: tuple[str, ...],
    max_slots: int = 4,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
    """Align a and b via LCS; return (pattern, slots_a, slots_b) if valid 1..max_slots construction."""
    matches = _lcs_alignment(a, b)
    if not matches:
        return None

    pat: list[str] = []
    slots_a: list[str] = []
    slots_b: list[str] = []
    slot_idx = 0
    prev_i = -1
    prev_j = -1

    for i, j in matches + [(len(a), len(b))]:
        gap_a = a[prev_i + 1 : i]
        gap_b = b[prev_j + 1 : j]
        if gap_a or gap_b:
            if not gap_a or not gap_b:
                # One-sided insertion/deletion weakens strict slot alignment
                return None
            # Collapse contiguous multi-token gap into 1 slot only if length <= 2
            if len(gap_a) > 2 or len(gap_b) > 2:
                return None
            if slot_idx >= max_slots:
                return None
            pat.append(f"<S{slot_idx}>")
            slots_a.append("".join(gap_a) if len(gap_a) == 1 else " ".join(gap_a))
            slots_b.append("".join(gap_b) if len(gap_b) == 1 else " ".join(gap_b))
            slot_idx += 1
        if i < len(a):
            pat.append(a[i])
        prev_i = i
        prev_j = j

    n_anchors = sum(1 for tk in pat if not (tk.startswith("<S") and tk.endswith(">")))
    if slot_idx == 0 or n_anchors == 0 or n_anchors < (slot_idx - 1):
        return None
    return tuple(pat), tuple(slots_a), tuple(slots_b)


def _match_pattern(pattern: tuple[str, ...], tokens: tuple[str, ...]) -> dict[int, list[str]] | None:
    """Exact dynamic match of construction `pattern` onto `tokens`, returning slot -> token list."""
    p_len = len(pattern)
    t_len = len(tokens)
    memo: dict[tuple[int, int], dict[int, list[str]] | None] = {}

    def _rec(pi: int, ti: int) -> dict[int, list[str]] | None:
        key = (pi, ti)
        if key in memo:
            return memo[key]
        if pi == p_len and ti == t_len:
            return {}
        if pi == p_len or ti > t_len:
            return None
        tok = pattern[pi]
        if tok.startswith("<S") and tok.endswith(">"):
            sidx = int(tok[2:-1])
            # Match 1..3 tokens greedily preferring shorter spans first (tight binding)
            for span_len in (1, 2, 3):
                if ti + span_len <= t_len:
                    sub = _rec(pi + 1, ti + span_len)
                    if sub is not None:
                        res = dict(sub)
                        res[sidx] = list(tokens[ti : ti + span_len])
                        memo[key] = res
                        return res
            memo[key] = None
            return None
        if ti < t_len and tokens[ti] == tok:
            res = _rec(pi + 1, ti + 1)
            memo[key] = res
            return res
        memo[key] = None
        return None

    return _rec(0, 0)


class GrammarInducer:
    """Zero-prior grammar induction with Inverted Token Index (polarity lives in `opposition_learner.py`)."""

    def __init__(self, k_neighbors: int = 25, max_slots: int = 4) -> None:
        self.k_neighbors = k_neighbors
        self.max_slots = max_slots
        self.utterances: list[tuple[str, ...]] = []
        self.inv_index: dict[str, list[int]] = defaultdict(list)
        self.constructions: dict[str, Construction] = {}
        self.pattern_to_cid: dict[tuple[str, ...], str] = {}


    def _retrieve_neighbors(self, tokens: tuple[str, ...]) -> list[int]:
        scores: Counter[int] = Counter()
        for tk in sorted(set(tokens)):  # fixed order: most_common ties must not depend on PYTHONHASHSEED
            postings = self.inv_index.get(tk, [])
            # Sample across full posting history (evenly strided + recent) so early frames pair with late tokens
            if len(postings) > 80:
                step = max(1, len(postings) // 40)
                sample_ids = postings[::step][:40] + postings[-40:]
            else:
                sample_ids = postings
            for uid in set(sample_ids):
                scores[uid] += 1
        if not scores:
            return []
        ranked = [uid for uid, _ in scores.most_common(self.k_neighbors * 4)]
        half = max(1, self.k_neighbors // 2)
        picked = list(ranked[:half])
        seen = set(picked)
        # Stride through lower-overlap neighbors (different slot fillers sharing functional anchors)
        tail = ranked[half:]
        if tail:
            step = max(1, len(tail) // max(1, self.k_neighbors - len(picked)))
            for uid in tail[::step]:
                if uid not in seen:
                    picked.append(uid)
                    seen.add(uid)
                if len(picked) >= self.k_neighbors:
                    break
        return picked

    def observe_utterance(self, tokens: Iterable[str]) -> ParseMatch:
        toks = tuple(tokens)
        if not toks:
            return ParseMatch(None, {}, [], [], 0.0)

        # 1. Align with bounded K_neighbors past utterances retrieved via Inverted Index
        nbr_ids = self._retrieve_neighbors(toks)
        for uid in nbr_ids:
            past = self.utterances[uid]
            if len(past) == len(toks) and past == toks:
                continue
            ext = _extract_construction_from_pair(past, toks, max_slots=self.max_slots)
            if ext is None:
                continue
            pat, sa, sb = ext
            if pat not in self.pattern_to_cid:
                cid = f"C_{len(self.constructions):04d}"
                self.pattern_to_cid[pat] = cid
                c = Construction(cid=cid, pattern=pat, n_slots=len(sa), support_count=2, examples=[sa, sb])
                self.constructions[cid] = c
            else:
                cid = self.pattern_to_cid[pat]
                c = self.constructions[cid]
                c.support_count += 1
                if sb not in c.examples[-60:]:
                    c.examples.append(sb)
                    if len(c.examples) > 80:
                        c.examples = c.examples[-80:]

        # 2. Record utterance & inverted index
        uid_new = len(self.utterances)
        self.utterances.append(toks)
        for tk in set(toks):
            self.inv_index[tk].append(uid_new)

        return self.parse_tokens(toks)

    def _slot_diversities(self, c: Construction) -> list[int]:
        if not c.examples:
            return [0] * c.n_slots
        return [len({ex[k] for ex in c.examples if k < len(ex)}) for k in range(c.n_slots)]

    def parse_tokens(self, tokens: Iterable[str]) -> ParseMatch:
        """Match tokens onto most productive high-support construction (falls back softly on unseen phrasings)."""
        toks = tuple(tokens)
        if not toks:
            return ParseMatch(None, {}, [], [], 0.0)

        candidates: list[tuple[Construction, dict[int, list[str]], int]] = []
        for c in self.constructions.values():
            if len(c.pattern) > len(toks):
                continue
            bind = _match_pattern(c.pattern, toks)
            if bind is not None:
                n_anchors = sum(1 for i in range(len(c.pattern)) if not c.is_slot(i))
                candidates.append((c, bind, n_anchors))

        # Remove over-specified constructions subsumed by a productive equal-length general construction
        # (e.g., ('デヴお', 'さん', 'は', '<S0>', 'を', 'なでた') is subsumed by ('<S0>', 'さん', 'は', '<S1>', 'を', '<S2>') when slots are productive)
        filtered: list[tuple[Construction, dict[int, list[str]], int]] = []
        for c, bind, n_anc in candidates:
            subsumed = False
            for c_alt, _, _ in candidates:
                if c_alt.cid == c.cid or len(c_alt.pattern) != len(c.pattern):
                    continue
                if c_alt.support_count < 2:
                    continue
                divs = self._slot_diversities(c_alt)
                generalizes = True
                slot_idx = 0
                replaced_concrete = False
                for p_alt, p_cur in zip(c_alt.pattern, c.pattern):
                    is_s_alt = p_alt.startswith("<S") and p_alt.endswith(">")
                    is_s_cur = p_cur.startswith("<S") and p_cur.endswith(">")
                    if is_s_alt and is_s_cur:
                        slot_idx += 1
                        continue
                    if p_alt == p_cur:
                        continue
                    if is_s_alt and not is_s_cur and divs[slot_idx] >= 2:
                        replaced_concrete = True
                        slot_idx += 1
                        continue
                    generalizes = False
                    break
                if generalizes and replaced_concrete:
                    subsumed = True
                    break
            if not subsumed:
                filtered.append((c, bind, n_anc))

        best_c: Construction | None = None
        best_bind: dict[int, list[str]] | None = None
        best_score = -1.0
        for c, bind, n_anchors in filtered:
            exact_len_bonus = 4.0 if len(c.pattern) == len(toks) else 0.0
            divs = self._slot_diversities(c)
            prod_slots = sum(1 for d in divs if d >= 2)
            # Prefer exact-pattern match covering functional anchors + productive multi-filler slots + high support
            sc = (
                exact_len_bonus
                + (n_anchors * 1.6)
                + (prod_slots * 1.2)
                + min(12.0, 0.35 * c.support_count)
            )
            if sc > best_score:
                best_score = sc
                best_c = c
                best_bind = bind

        if best_c is not None and best_bind is not None:
            core = [tok for k in sorted(best_bind) for tok in best_bind[k]]
            anchors = [best_c.pattern[i] for i in range(len(best_c.pattern)) if not best_c.is_slot(i)]
            return ParseMatch(best_c.cid, best_bind, core, anchors, specificity=best_score)

        # Unseen phrasing fallback: separate tokens appearing frequently as fixed anchors vs low-freq content fillers
        anchor_vocab = {
            c.pattern[i]
            for c in self.constructions.values()
            if c.support_count >= 3
            for i in range(len(c.pattern))
            if not c.is_slot(i)
        }
        fillers = [tk for tk in toks if tk not in anchor_vocab]
        anchors = [tk for tk in toks if tk in anchor_vocab]
        bind_fallback = {idx: [f] for idx, f in enumerate(fillers)}
        return ParseMatch(None, bind_fallback, fillers or list(toks), anchors, specificity=0.25 if fillers else 0.0)

    def export_state(self) -> dict:
        return {
            "utterances": [list(u) for u in self.utterances],
            "constructions": {
                cid: {
                    "pattern": list(c.pattern),
                    "n_slots": c.n_slots,
                    "support_count": c.support_count,
                    "examples": [list(e) for e in c.examples],
                }
                for cid, c in self.constructions.items()
            },
        }

    @classmethod
    def from_state(cls, state: dict) -> GrammarInducer:
        g = cls()
        for u in state["utterances"]:
            toks = tuple(u)
            uid = len(g.utterances)
            g.utterances.append(toks)
            for tk in set(toks):
                g.inv_index[tk].append(uid)
        for cid, raw in state["constructions"].items():
            pat = tuple(raw["pattern"])
            c = Construction(
                cid=cid,
                pattern=pat,
                n_slots=int(raw["n_slots"]),
                support_count=int(raw["support_count"]),
                examples=[tuple(e) for e in raw["examples"]],
            )
            g.constructions[cid] = c
            g.pattern_to_cid[pat] = cid
        # Older brains may still carry signal-format keys (pair_conflict, neg_surface_counts, ...): ignored.
        return g


class ExactStringMemoryParser:
    """Simple baseline for 12B: exact memorized sentence lookup only (zero slot generalization)."""

    def __init__(self) -> None:
        self.seen: dict[tuple[str, ...], list[str]] = {}

    def observe_utterance(self, tokens: Iterable[str], slots: list[str] | None = None) -> None:
        t = tuple(tokens)
        self.seen[t] = slots if slots is not None else []

    def parse_tokens(self, tokens: Iterable[str]) -> list[str]:
        return self.seen.get(tuple(tokens), [])
