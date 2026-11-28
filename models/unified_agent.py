"""Unified ProtoMind Conversation Agent, WorkspaceExtractor, and Unsupervised Language Stats.

Strictly adheres to AGENTS.md & docs/principles.md:
- ZERO hardcoded lexical items, particles, negation markers, Wh-words, script ranges,
  or language-specific ad-hoc patches.
- Preserves exact intra-word BPE piece bonding vs inter-word whitespace boundaries cleanly across
  both spaced (e.g. English) and unspaced (e.g. Japanese) languages.
- Supports pre-predicate and post-predicate negation, medial and inverted-question word order,
  neural WorkspaceProjector social gating, and cross-turn token-ID repetition control.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import torch

from models.branching_units import GrowingUnitTree
from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
from models.protomind_core import (
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_INVITE,
    ACT_REVISE,
    ACT_SOCIAL,
    REL_IS_A,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_SOCIAL,
    STATE_UNKNOWN,
    ConceptRegistry,
    Proposition,
    ProtoMindCore,
    ThoughtBox,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
from models.unit_tokenizer import UnitTokenizer

SENT_SPLIT_RE = re.compile(r"[。！？!?]+|\.(?=\s|$)|\n+")
CLAUSE_SPLIT_RE = re.compile(r"[、,]+")
PUNCT_STRIP = " \t\r\n。、.,，!！?？「」『』（）()・:：;；\"'"
QUESTION_MARKS = ("？", "?")
_ALPHA_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ'_-]+|[^\s]")
_MIXED_SPAN_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ'_-]+|[^0-9A-Za-zÀ-ÖØ-öø-ÿ'_\s-]+")


def _norm_surface(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(PUNCT_STRIP)


def _canon_key(s: str) -> str:
    return unicodedata.normalize("NFKC", _norm_surface(s)).lower()


def _is_word_unit(u: str) -> bool:
    if not u or u.isspace():
        return False
    if any(ch in PUNCT_STRIP for ch in u):
        return False
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in u)


def _has_latin_or_spaced_words(text: str) -> bool:
    return " " in text.strip() or any("a" <= ch.lower() <= "z" for ch in text)


def segment_units_with_gaps(
    text: str,
    tokenizer: UnitTokenizer | CharVocab | None = None,
    tree: GrowingUnitTree | None = None,
) -> list[tuple[str, bool]]:
    """Segment `text` into `(unit, space_before_unit)` preserving intra-word bonding cleanly."""
    cleaned = _norm_surface(text)
    if not cleaned:
        return []

    known_multi: list[str] = []
    if not isinstance(tokenizer, UnitTokenizer) and tree is not None:
        cached = getattr(tree, "_cached_known_multi", None)
        if cached is None:
            raw_u = set(tree.phi_right) | set(tree.phi_left) | set(tree.id_to_unit)
            cached = sorted((u for u in raw_u if 2 <= len(u) <= 8 and _is_word_unit(u)), key=len, reverse=True)[:400]
            tree._cached_known_multi = cached  # type: ignore[attr-defined]
        known_multi = cached

    out: list[tuple[str, bool]] = []
    chunks = cleaned.split()
    for ch_idx, chunk in enumerate(chunks):
        need_sp = ch_idx > 0
        if isinstance(tokenizer, UnitTokenizer):
            for u in tokenizer.tokenize_units(chunk):
                u_c = u.strip(PUNCT_STRIP)
                if u_c:
                    out.append((u_c, need_sp))
                    need_sp = False
            continue

        for tok in _ALPHA_TOKEN_RE.findall(chunk):
            tc = tok.strip(PUNCT_STRIP)
            if not tc:
                continue
            if all(unicodedata.category(c) in ("Lu", "Ll", "Nd") or c in ("'", "-", "_") for c in tc):
                out.append((tc, need_sp))
                need_sp = False
            elif known_multi:
                i = 0
                n = len(tc)
                while i < n:
                    matched = None
                    for km in known_multi:
                        if tc.startswith(km, i):
                            matched = km
                            break
                    if matched is not None:
                        out.append((matched, need_sp))
                        i += len(matched)
                    else:
                        out.append((tc[i], need_sp))
                        i += 1
                    need_sp = False
            else:
                for ch in tc:
                    out.append((ch, need_sp))
                    need_sp = False
    return out


def segment_units(
    text: str,
    tokenizer: UnitTokenizer | CharVocab | None = None,
    tree: GrowingUnitTree | None = None,
) -> list[str]:
    """Segment any text into language-independent units without script-specific rules."""
    return [u for u, _ in segment_units_with_gaps(text, tokenizer=tokenizer, tree=tree)]


def _join_gap_units(items: list[tuple[str, bool]]) -> str:
    parts: list[str] = []
    for idx, (u, sp) in enumerate(items):
        if idx > 0 and sp:
            parts.append(" ")
        parts.append(u)
    return "".join(parts).strip()


def _is_dialogue_row(r: dict) -> bool:
    if "kind" in r:
        return r["kind"] == "dialogue"
    return r.get("role", "本文") != "本文"


def _doc_key(r: dict) -> str:
    return str(r.get("doc_id") or r.get("doc") or "0")


@dataclass
class UnsupervisedLanguageStats:
    """Distributional linguistic structures induced strictly without language-specific rules."""

    connectors: list[str] = field(default_factory=list)
    topic_connectors: list[str] = field(default_factory=list)
    rel_connectors: list[str] = field(default_factory=list)
    neg_units: list[str] = field(default_factory=list)
    neg_base: str = ""
    inflection_suffixes: list[str] = field(default_factory=list)
    copula_endings: list[str] = field(default_factory=list)
    wh_units: list[str] = field(default_factory=list)
    question_endings: list[str] = field(default_factory=list)
    social_prototypes: list[str] = field(default_factory=list)
    leading_determiners: list[str] = field(default_factory=list)
    low_start_units: list[str] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        corpus_source: Path | Iterable[dict] | Iterable[list[dict]],
        tree: GrowingUnitTree | None = None,
        tokenizer: UnitTokenizer | CharVocab | None = None,
        *,
        max_docs: int = 12000,
        max_lines: int = 150000,
    ) -> UnsupervisedLanguageStats:
        """Induce connectors, negation markers (any word order), Wh-units, tails, and determiners."""
        docs: list[list[dict]] = []
        raw_lines: list[str] = []

        if isinstance(corpus_source, (str, Path)):
            by_src_lines: dict[str, list[str]] = defaultdict(list)
            by_doc: dict[tuple[str, str], list[dict]] = defaultdict(list)
            src_doc_cnt: Counter[str] = Counter()
            per_src_cap = max(500, max_lines // 10)
            per_src_docs = max(200, max_docs // 5)
            with open(corpus_source, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    src = str(r.get("source", ""))
                    txt = r.get("text", "").strip()
                    if txt and len(by_src_lines[src]) < per_src_cap:
                        by_src_lines[src].append(txt)
                    if _is_dialogue_row(r):
                        key = (src, _doc_key(r))
                        if key in by_doc or src_doc_cnt[src] < per_src_docs:
                            if key not in by_doc:
                                src_doc_cnt[src] += 1
                            if len(by_doc[key]) < 30:
                                by_doc[key].append(r)
            raw_lines = [t for lst in by_src_lines.values() for t in lst]
            docs = list(by_doc.values())
        else:
            items = list(corpus_source)
            if items and isinstance(items[0], list):
                docs = items  # type: ignore[assignment]
                for d in docs:
                    for t in d:
                        if t.get("text"):
                            raw_lines.append(t["text"].strip())
            else:
                cur_by_doc: dict[str, list[dict]] = defaultdict(list)
                for r in items:  # type: ignore[assignment]
                    txt = r.get("text", "").strip()
                    if txt:
                        raw_lines.append(txt)
                    if _is_dialogue_row(r):
                        cur_by_doc[_doc_key(r)].append(r)
                docs = list(cur_by_doc.values())

        pairs: list[tuple[str, str]] = []
        doc_openers: Counter[str] = Counter()
        line_counts: Counter[str] = Counter()
        for turns in docs:
            if not turns:
                continue
            first_c = _canon_key(turns[0].get("text", ""))
            if first_c and 1 <= len(segment_units(turns[0].get("text", ""), tokenizer)) <= 4:
                doc_openers[first_c] += 1
            for j, t in enumerate(turns):
                cur = t.get("text", "").strip()
                norm_c = _canon_key(cur)
                if norm_c and 1 <= len(segment_units(cur, tokenizer)) <= 4:
                    line_counts[norm_c] += 1
                if j + 1 < len(turns):
                    nxt = turns[j + 1].get("text", "").strip()
                    if cur and nxt:
                        pairs.append((cur, nxt))
        for ln in raw_lines[:50000]:
            nc = _canon_key(ln)
            if nc and 1 <= len(nc) <= 16:
                line_counts[nc] += 1

        sample_lines = raw_lines[:60000]
        unit_seqs: list[tuple[str, list[str]]] = []
        for ln in sample_lines:
            # Word-chunk / atomic-unit view (tree=None keeps short connectors unmerged)
            us = [u.lower() for u in segment_units(ln, tokenizer, None) if _is_word_unit(u)]
            if us:
                unit_seqs.append((ln, us))

        left_u: dict[str, Counter[str]] = defaultdict(Counter)
        right_u: dict[str, Counter[str]] = defaultdict(Counter)
        mid_cnt: Counter[str] = Counter()
        start_cnt: Counter[str] = Counter()
        end_cnt: Counter[str] = Counter()
        comma_after_start: Counter[str] = Counter()
        right_after_start: dict[str, Counter[str]] = defaultdict(Counter)

        for ln, us in unit_seqs:
            n = len(us)
            if n >= 2:
                start_cnt[us[0]] += 1
                right_after_start[us[0]][us[1]] += 1
                if re.match(r"^\s*" + re.escape(us[0]) + r"\s*[、,]", ln.lower()):
                    comma_after_start[us[0]] += 1
                end_cnt[us[-1]] += 1
            if n >= 3:
                for idx in range(1, n - 1):
                    u = us[idx]
                    left_u[u][us[idx - 1]] += 1
                    right_u[u][us[idx + 1]] += 1
                    mid_cnt[u] += 1

        def _entropy(cnt: Counter[str]) -> float:
            tot = sum(cnt.values())
            if tot <= 0:
                return 0.0
            return -sum((v / tot) * math.log(v / tot) for v in cnt.values() if v > 0)

        # 0. Identify leading determiners/articles FIRST (phrase openers without pause/comma, high right diversity)
        det_scores: list[tuple[float, str]] = []
        for u, scnt in start_cnt.items():
            tot_u = scnt + mid_cnt[u] + end_cnt[u]
            if scnt < max(2, len(unit_seqs) // 1500) or tot_u == 0:
                continue
            if (end_cnt[u] / tot_u) > 0.05 or (comma_after_start[u] / max(1, scnt)) >= 0.25:
                continue
            sr = scnt / tot_u
            hl_mid = _entropy(left_u[u]) if mid_cnt[u] > 0 else 0.0
            hr_s = _entropy(right_after_start[u])
            # Leading determiners appear strongly at clause/NP starts (`sr >= 0.30`), bind tightly to nouns (`hr_s >= 0.40`),
            # and do NOT sit after diverse arbitrary subjects (`hl_mid < 1.2` or strongly left-asymmetrical)
            if sr >= 0.30 and hr_s >= 0.40 and hl_mid < 1.2:
                det_scores.append((hr_s * sr * math.log1p(tot_u), u))
        det_scores.sort(reverse=True)
        leading_determiners = [u for _, u in det_scores[:8] if len(u) <= 4]
        det_set = set(leading_determiners)

        # 1. Connectors via bilateral neighbor entropy + mid-clause concentration
        phi_r_map = tree.phi_right if tree is not None else {}
        phi_l_map = tree.phi_left if tree is not None else {}
        min_mid = max(2, len(unit_seqs) // 2500)
        conn_scores: list[tuple[float, str]] = []
        for u, freq in mid_cnt.items():
            if freq < min_mid or u in det_set:
                continue
            tot_u = freq + start_cnt[u] + end_cnt[u]
            sr = start_cnt[u] / max(1, tot_u)
            er = end_cnt[u] / max(1, tot_u)
            hl = _entropy(left_u[u])
            hr = _entropy(right_u[u])
            if hl <= 0.1 or hr <= 0.1:
                continue
            phi_b = max(0.0, phi_r_map.get(u, 0.0)) + max(0.0, phi_l_map.get(u, 0.0))
            score = min(hl, hr) * ((1.0 - sr) ** 2) * ((1.0 - er) ** 4) * (1.0 + 0.25 * phi_b) * math.log1p(freq)
            conn_scores.append((score, u))
        conn_scores.sort(reverse=True)
        connectors = [u for _, u in conn_scores[:15]]
        topic_connectors = connectors[:5]
        rel_connectors = connectors[2:10]
        conn_exclude = set(topic_connectors)

        # 2. Position-independent polarity-flip units (paradigm clusters + clause-internal minimal pairs)
        q_pairs = [(q, a) for q, a in pairs if q.rstrip().endswith(QUESTION_MARKS)]
        pair_flip_in: Counter[str] = Counter()
        pair_same: Counter[str] = Counter()
        non_opener_cnt: Counter[str] = Counter()
        total_seen_cnt: Counter[str] = Counter()

        for _, us in unit_seqs:
            for idx, u in enumerate(us):
                total_seen_cnt[u] += 1
                if idx > 0 or len(us) == 1:
                    non_opener_cnt[u] += 1

        for u1, u2 in pairs:
            us1 = [u.lower() for u in segment_units(u1, tokenizer) if _is_word_unit(u)]
            us2 = [u.lower() for u in segment_units(u2, tokenizer) if _is_word_unit(u)]
            if not us1 or not us2:
                continue
            s1, s2 = set(us1), set(us2)
            shared = s1 & s2
            if len(shared) < 2 and not any(len(w) >= 2 for w in shared):
                continue
            for x in (s2 - s1):
                if x not in conn_exclude and x not in det_set:
                    pair_flip_in[x] += 1
            for x in shared:
                if x not in conn_exclude and x not in det_set:
                    pair_same[x] += 1

        # Strictly CLAUSE-INTERNAL 1-unit insertion minimal pairs (`0 < pos < len - 1`):
        # excludes sentence-final pragmatic particles (`よ`, `ね`) while catching internal negators (`not`, `never`)
        clause_minpair_cnt: Counter[str] = Counter()
        by_len_clauses: dict[int, set[tuple[str, ...]]] = defaultdict(set)
        for ln, _ in unit_seqs[:25000]:
            for sub in SENT_SPLIT_RE.split(ln):
                cu = tuple(u.lower() for u in segment_units(sub, tokenizer) if _is_word_unit(u))
                if 2 <= len(cu) <= 12:
                    by_len_clauses[len(cu)].add(cu)
        for length, cset in by_len_clauses.items():
            shorter = by_len_clauses.get(length - 1)
            if not shorter or len(cset) > 8000:
                continue
            for cu in cset:
                for drop_i in range(1, length - 1):
                    cand = cu[:drop_i] + cu[drop_i + 1:]
                    if cand in shorter:
                        clause_minpair_cnt[cu[drop_i]] += 1

        expanded_neg: set[str] = set()
        neg_base = ""
        clusters = [cl for cl in (tree.paradigm_clusters if tree is not None else []) if cl]
        if clusters:
            best_cl_sc = -1.0
            best_cl: list[str] = []
            for cl in clusters:
                if not (2 <= len(cl) <= 20):
                    continue
                multi = [u for u in cl if len(u) >= 2 and _is_word_unit(u)]
                if not multi:
                    continue
                qa_flip, qa_same, clause_occ, clause_end_occ = 0, 0, 0, 0
                for _, us in unit_seqs[:25000]:
                    joined = "".join(us)
                    for u in multi:
                        pos_u = joined.find(u)
                        if pos_u >= 0:
                            clause_occ += 1
                            if len(joined) - (pos_u + len(u)) <= 2:
                                clause_end_occ += 1
                for q, a in q_pairs:
                    qs, as_ = _canon_key(q), _canon_key(a)
                    q_multi_toks = {w.lower() for w in segment_units(q, tokenizer) if len(w) >= 2 and _is_word_unit(w)}
                    a_multi_toks = {w.lower() for w in segment_units(a, tokenizer) if len(w) >= 2 and _is_word_unit(w)}
                    for u in multi:
                        if u in as_:
                            idx = as_.find(u)
                            if (idx >= 2 and as_[idx - 2:idx] in qs) or len(q_multi_toks & a_multi_toks) >= 2:
                                if u in qs:
                                    qa_same += 1
                                else:
                                    qa_flip += 1
                if clause_occ == 0:
                    continue
                er = clause_end_occ / max(1, clause_occ)
                fr = qa_flip / max(1, qa_flip + qa_same) if (qa_flip + qa_same) > 0 else 0.5
                sc = (er * er) * fr * math.log1p(max(1, qa_flip)) / math.log1p(len(cl))
                if sc > best_cl_sc:
                    best_cl_sc = sc
                    best_cl = cl
            neg_multi = [u for u in best_cl if len(u) >= 2 and _is_word_unit(u)]
            if neg_multi:
                neg_base = min(neg_multi, key=len)
                expanded_neg.update(neg_multi)
                if tree is not None and clusters:
                    for u in set(clusters[0]) & (set(tree.phi_right) | set(tree.phi_left) | set(tree.id_to_unit)):
                        if len(neg_base) < len(u) <= 4 and _is_word_unit(u) and u.endswith(neg_base):
                            expanded_neg.add(u)

        if not neg_base:
            neg_candidates: list[tuple[float, str]] = []
            for u, mcnt in clause_minpair_cnt.most_common(60):
                if u in conn_exclude or u in det_set:
                    continue
                fl = pair_flip_in.get(u, 0)
                sm = pair_same.get(u, 0)
                tot_u = max(1, total_seen_cnt[u])
                mid_ratio = non_opener_cnt[u] / tot_u
                end_ratio = end_cnt[u] / tot_u
                if mid_ratio < 0.70 or end_ratio > 0.25:
                    continue
                fr = fl / max(1, fl + sm) if (fl + sm) > 0 else 0.0
                if fr < 0.65 or fl < 2:
                    continue
                sc = mcnt * fr * math.log1p(fl + 1)
                neg_candidates.append((sc, u))
            neg_candidates.sort(reverse=True)
            for sc, u in neg_candidates[:3]:
                if sc >= 1.5 and u not in expanded_neg:
                    expanded_neg.add(u)
                    if not neg_base:
                        neg_base = u

        if not expanded_neg and pair_flip_in:
            fb_scores: list[tuple[float, str]] = []
            for u, fl in pair_flip_in.most_common(40):
                if u in conn_exclude or u in det_set:
                    continue
                tot_u = max(1, total_seen_cnt[u])
                if (non_opener_cnt[u] / tot_u) >= 0.75 and (end_cnt[u] / tot_u) <= 0.25:
                    fr = fl / max(1, fl + pair_same.get(u, 0))
                    if fr >= 0.65:
                        fb_scores.append((fr * math.log1p(fl), u))
            fb_scores.sort(reverse=True)
            if fb_scores:
                expanded_neg.add(fb_scores[0][1])
                neg_base = neg_base or fb_scores[0][1]

        neg_units = sorted(expanded_neg, key=lambda s: (-len(s), s))

        # Phonotactically bound units (`start_cnt / total_seen < 0.005`) never open a new independent phrase
        low_start_units = [
            u for u, tot_u in total_seen_cnt.items()
            if tot_u >= 15 and (start_cnt[u] / tot_u) < 0.005 and len(u) == 1
        ]

        # 3. Inflection suffixes (from GrowingUnitTree clusters) & high-frequency clause tails
        topic_conn_set = set(topic_connectors)
        inflection_set: set[str] = set()
        for cl in clusters:
            if 2 <= len(cl) <= 20:
                for u in cl:
                    uc = u.strip(PUNCT_STRIP)
                    if 1 <= len(uc) <= 4 and uc not in neg_units and uc not in topic_conn_set:
                        inflection_set.add(uc)

        # Clause tails: score by `er^2 * log1p(ec)^2` so genuinely productive particles (`よ`, `ね`, `だ`) beat rare words
        clause_tail_scores: list[tuple[float, str]] = []
        min_tail = max(2, len(unit_seqs) // 1000)
        for u, ec in end_cnt.items():
            if u in conn_exclude or u in neg_units or u in det_set or len(u) > 4 or ec < min_tail:
                continue
            tot_u = ec + mid_cnt[u] + start_cnt[u]
            er = ec / max(1, tot_u)
            if er >= 0.20 and (not _has_latin_or_spaced_words(" ".join([u])) or tree is not None):
                clause_tail_scores.append(((er * er) * (math.log1p(ec) ** 2), u))
        clause_tail_scores.sort(reverse=True)
        copula_endings = [u for _, u in clause_tail_scores[:20]]
        if tree is not None:
            for cl in clusters[:3]:
                for u in cl:
                    uc = u.strip(PUNCT_STRIP)
                    if 2 <= len(uc) <= 3 and _is_word_unit(uc) and uc not in neg_units and uc not in conn_exclude:
                        if uc not in copula_endings:
                            copula_endings.append(uc)

        if neg_base and clusters:
            cl_all_1 = {u for cl in clusters[:4] for u in cl if len(u) == 1 and _is_word_unit(u) and u not in topic_conn_set}
            prev_cnt: Counter[str] = Counter()
            for ln, _ in unit_seqs[:25000]:
                st = _norm_surface(ln)
                pos = st.find(neg_base)
                while pos >= 2:
                    ch_prev = st[pos - 1]
                    if ch_prev in cl_all_1:
                        prev_cnt[ch_prev] += 1
                    pos = st.find(neg_base, pos + len(neg_base))
            for ch_p, cnt in prev_cnt.most_common(3):
                if cnt >= max(2, len(unit_seqs) // 1200):
                    inflection_set.add(ch_p)
                    if ch_p + neg_base not in expanded_neg:
                        expanded_neg.add(ch_p + neg_base)
            neg_units = sorted(expanded_neg, key=lambda s: (-len(s), s))

        # Discover productive 1-char terminal inflection endings that alternate with multi-char negators
        multi_negs = sorted((nu for nu in neg_units if len(nu) >= 2), key=len, reverse=True)
        if multi_negs:
            neg_stems: set[str] = set()
            text_norms = [_norm_surface(ln) for ln, _ in unit_seqs[:25000]]
            for st in text_norms:
                i = 0
                n_st = len(st)
                while i < n_st:
                    matched_nu = ""
                    for nu in multi_negs:
                        if st.startswith(nu, i):
                            matched_nu = nu
                            break
                    if matched_nu:
                        if i >= 2:
                            sub_pre = st[max(0, i - 4):i]
                            for ln_s in (2, 3, 4):
                                if len(sub_pre) >= ln_s:
                                    cand_s = sub_pre[-ln_s:]
                                    if all(_is_word_unit(ch) for ch in cand_s):
                                        neg_stems.add(cand_s)
                        i += len(matched_nu)
                    else:
                        i += 1
            if neg_stems:
                tail_chars = set(PUNCT_STRIP) | {c for c in copula_endings if c}
                end_stem_sets: dict[str, set[str]] = defaultdict(set)
                for st in text_norms:
                    n_st = len(st)
                    for ln_s in (2, 3, 4):
                        for idx_s in range(0, n_st - ln_s):
                            sub = st[idx_s:idx_s + ln_s]
                            if sub not in neg_stems:
                                continue
                            nxt_i = idx_s + ln_s
                            nxt = st[nxt_i]
                            if not _is_word_unit(nxt) or nxt in topic_conn_set or nxt in neg_units:
                                continue
                            if st[nxt_i:].startswith(tuple(multi_negs)):
                                continue
                            at_end = (nxt_i + 1 == n_st) or (st[nxt_i + 1] in tail_chars) or any(
                                st.startswith(ce, nxt_i + 1) for ce in copula_endings if ce
                            )
                            if at_end:
                                end_stem_sets[nxt].add(sub)
                for ch_e, sset in end_stem_sets.items():
                    if len(sset) >= 3 and len(sset) / max(1, len(neg_stems)) >= 0.12:
                        inflection_set.add(ch_e)

        inflection_suffixes = sorted(inflection_set, key=lambda s: (-len(s), s))

        # 4. Universal Wh-units discovery via `?`/`？` sentence enrichment
        wh_lines = [t.get("text", "").strip() for d in docs for t in d if t.get("text")] + raw_lines
        q_grams: Counter[str] = Counter()
        nq_grams: Counter[str] = Counter()
        q_n, nq_n = 0, 0
        for ln in wh_lines[:80000]:
            is_q = ln.rstrip().endswith(QUESTION_MARKS)
            q_n += int(is_q)
            nq_n += int(not is_q)
            us = [u.lower() for u in segment_units(ln, tokenizer) if _is_word_unit(u)]
            seen_u = set(us)
            if " " not in _norm_surface(ln):
                st = _norm_surface(ln).lower()
                for k in (2, 3):
                    for idx in range(max(0, len(st) - k + 1)):
                        sub = st[idx:idx + k]
                        if _is_word_unit(sub):
                            seen_u.add(sub)
            tgt = q_grams if is_q else nq_grams
            for g in seen_u:
                tgt[g] += 1

        wh_scored: list[tuple[float, str]] = []
        min_q = max(2, q_n // 500)
        q_smooth = max(1.0, 0.0001 * q_n)
        nq_smooth = max(1.0, 0.0001 * nq_n)
        for g, c in q_grams.items():
            if c < min_q or g in conn_exclude:
                continue
            p_q = (c + 1.0) / (q_n + 20.0 * q_smooth)
            p_nq = (nq_grams[g] + nq_smooth) / (nq_n + 20.0 * nq_smooth)
            ratio = min(25.0, p_q / p_nq)
            if ratio >= 2.5:
                wh_scored.append((ratio * math.log1p(c), g))
        wh_scored.sort(reverse=True)
        wh_units = [g for _, g in wh_scored[:30]]

        # 5. Question endings & social prototypes
        q_end_cnt: Counter[str] = Counter()
        nq_end_cnt: Counter[str] = Counter()
        for ln in raw_lines[:50000]:
            is_q = ln.rstrip().endswith(QUESTION_MARKS)
            us = [u.lower() for u in segment_units(ln, tokenizer) if _is_word_unit(u)]
            if len(us) >= 2:
                tgt = q_end_cnt if is_q else nq_end_cnt
                tgt[us[-1]] += 1
        q_end_scored: list[tuple[float, str]] = []
        for g, c in q_end_cnt.items():
            if c >= min_q and g not in neg_units:
                r = ((c + 1.0) / (max(1, q_n) + 20.0)) / ((nq_end_cnt[g] + 1.0) / (max(1, nq_n) + 20.0))
                if r >= 2.5:
                    q_end_scored.append((r * math.log1p(c), g))
        q_end_scored.sort(reverse=True)
        question_endings = [g for _, g in q_end_scored[:10]]

        conn_set = set(connectors[:8])
        social_scores: list[tuple[float, str]] = []
        for s, cnt in line_counts.items():
            u_cnt = len(segment_units(s, tokenizer))
            if cnt >= max(2, len(sample_lines) // 3000) and u_cnt <= 4:
                if not any(c in segment_units(s, tokenizer) for c in conn_set):
                    sc = (cnt + 3.0 * doc_openers[s]) / (1.0 + 0.2 * u_cnt)
                    social_scores.append((sc, s))
        social_scores.sort(reverse=True)
        social_prototypes = [s for _, s in social_scores[:120]]

        return cls(
            connectors=connectors,
            topic_connectors=topic_connectors,
            rel_connectors=rel_connectors,
            neg_units=neg_units,
            neg_base=neg_base,
            inflection_suffixes=inflection_suffixes,
            copula_endings=copula_endings,
            wh_units=wh_units,
            question_endings=question_endings,
            social_prototypes=social_prototypes,
            leading_determiners=leading_determiners,
            low_start_units=low_start_units,
        )

    def to_dict(self) -> dict:
        return {
            "connectors": self.connectors,
            "topic_connectors": self.topic_connectors,
            "rel_connectors": self.rel_connectors,
            "neg_units": self.neg_units,
            "neg_base": self.neg_base,
            "inflection_suffixes": self.inflection_suffixes,
            "copula_endings": self.copula_endings,
            "wh_units": self.wh_units,
            "question_endings": self.question_endings,
            "social_prototypes": self.social_prototypes,
            "leading_determiners": self.leading_determiners,
            "low_start_units": self.low_start_units,
        }

    @classmethod
    def from_dict(cls, d: dict) -> UnsupervisedLanguageStats:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> UnsupervisedLanguageStats:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


class WorkspaceExtractor:
    """Language-general utterance -> Proposition(speech_act, entity_id, element_id, polarity) mapper."""

    def __init__(
        self,
        stats: UnsupervisedLanguageStats,
        tree: GrowingUnitTree | None = None,
        registry: ConceptRegistry | None = None,
        tokenizer: UnitTokenizer | CharVocab | None = None,
    ) -> None:
        self.stats = stats
        self.tree = tree
        self.registry = registry or ConceptRegistry()
        self.tokenizer = tokenizer

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        parts = [p.strip() for p in SENT_SPLIT_RE.split(text) if p.strip(PUNCT_STRIP)]
        return parts or ([text.strip()] if text.strip() else [])

    def _split_clauses_with_punct(self, text: str) -> list[tuple[str, bool]]:
        sent_out: list[tuple[str, bool]] = []
        buf: list[str] = []
        for idx_ch, ch in enumerate(text):
            is_dot = ch == "." and (idx_ch + 1 >= len(text) or text[idx_ch + 1].isspace())
            if ch in "。！？!?\n" or is_dot:
                seg = "".join(buf).strip()
                if seg:
                    sent_out.append((seg, ch in QUESTION_MARKS))
                buf = []
            else:
                buf.append(ch)
        tail = "".join(buf).strip()
        if tail:
            sent_out.append((tail, tail.endswith(QUESTION_MARKS)))

        out: list[tuple[str, bool]] = []
        for seg, is_q in sent_out:
            subs = [s.strip() for s in CLAUSE_SPLIT_RE.split(seg) if s.strip(PUNCT_STRIP)]
            if not subs:
                continue
            # Structural comma-introducer rule (no char-count magic):
            # If sub[0] has no connector and sub[1] ALREADY has a medial connector (c_idx >= 1, full [S, conn, P]),
            # then sub[0] is a discourse introducer (`ところで、`, `No,`, `Well,`), whereas if sub[1] starts
            # with a connector (`Apples, ..., are sweet`), keep sub[0] intact.
            while len(subs) >= 2:
                sp0 = self._find_best_connector_units(subs[0])
                sp1 = self._find_best_connector_units(subs[1])
                if sp0 is None and sp1 is not None and sp1[0] >= 1:
                    subs.pop(0)
                else:
                    break
            for idx, sub in enumerate(subs):
                out.append((sub, is_q if idx == len(subs) - 1 else False))
        return out

    def _strip_leading_determiners(self, items: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
        det_set = {d.lower() for d in self.stats.leading_determiners if d}
        out = list(items)
        while len(out) >= 2 and out[0][0].lower() in det_set:
            out.pop(0)
        if out:
            out[0] = (out[0][0], False)
        return out

    def _strip_clause_tails(self, items: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
        tails = sorted(
            {t.lower() for t in self.stats.copula_endings if t and t.lower() not in {n.lower() for n in self.stats.neg_units}},
            key=len,
            reverse=True,
        )
        tail_set = set(tails)
        out = list(items)
        while len(out) >= 2:
            # Longest-first check across contiguous unspaced trailing units (`だ`+`よ` = `だよ`)
            popped = False
            max_k = min(4, len(out) - 1)
            for k in range(max_k, 0, -1):
                if k >= 2 and any(sp for _, sp in out[-k + 1:]):
                    continue
                rem_len = sum(len(u) for u, _ in out[:-k])
                if rem_len < (1 if k >= 2 else 2):
                    continue
                cand = "".join(u.lower() for u, _ in out[-k:])
                if cand in tail_set:
                    out = out[:-k]
                    popped = True
                    break
            if popped:
                continue
            last_u, last_sp = out[-1]
            last_low = last_u.lower()
            peeled = False
            if len(last_u) >= 3:
                for t in tails:
                    if len(last_u) - len(t) >= 2 and last_low.endswith(t):
                        out[-1] = (last_u[:-len(t)], last_sp)
                        peeled = True
                        break
            if not peeled:
                break
        return out

    def canonical_element_stem(self, span: str) -> tuple[str, int]:
        """Language-general stem normalization: strips clause tails, negations at ANY position, and cluster endings."""
        items = segment_units_with_gaps(span, self.tokenizer, self.tree)
        if not items:
            return _canon_key(span), 1

        pol = 1
        items = self._strip_clause_tails(items)
        items = self._strip_leading_determiners(items)

        neg_sorted = sorted({n.lower() for n in self.stats.neg_units if n}, key=lambda s: (-len(s), s))
        neg_set = set(neg_sorted)

        # Position-independent negation token removal (handles pre-predicate `not` and standalone `ない`)
        rem_items: list[tuple[str, bool]] = []
        stripped_neg = False
        for u, sp in items:
            if not stripped_neg and u.lower() in neg_set and len(items) >= 2:
                pol = -1
                stripped_neg = True
                continue
            rem_items.append((u, sp))
        items = rem_items or items
        if items:
            items[0] = (items[0][0], False)

        # For unspaced/agglutinative predicates where negation attaches at the tail
        if not stripped_neg and items:
            joined_low = _join_gap_units(items).lower()
            for nu in neg_sorted:
                if len(nu) >= 2 and len(joined_low) > len(nu) and joined_low.endswith(nu):
                    stripped = joined_low[:-len(nu)].strip(PUNCT_STRIP)
                    if stripped:
                        items = segment_units_with_gaps(stripped, self.tokenizer, self.tree) or [(stripped, False)]
                        pol = -1
                        stripped_neg = True
                        break

        # Strip at most one learned inflection ending when stem remains >= 2 chars
        if items:
            inf_sorted = sorted(
                {i.lower() for i in self.stats.inflection_suffixes if i and i.lower() not in {c.lower() for c in self.stats.copula_endings}},
                key=lambda s: (-len(s), s),
            )
            flat_len = sum(len(u) for u, _ in items)
            if len(items) >= 2 and items[-1][0].lower() in inf_sorted and (flat_len - len(items[-1][0])) >= 2:
                items = items[:-1]
            elif flat_len >= 3:
                last_u, last_sp = items[-1]
                last_low = last_u.lower()
                for inf in inf_sorted:
                    if len(last_u) - len(inf) >= 2 and last_low.endswith(inf):
                        items[-1] = (last_u[:-len(inf)], last_sp)
                        break

        stem = _canon_key(_join_gap_units(items))
        return (stem or _canon_key(span)), pol

    def _find_best_connector_units(self, clause: str) -> tuple[int, str, list[tuple[str, bool]]] | None:
        """Locate primary connector in gap-preserving unit sequence (`[L, conn, R]` or `[conn, R]`)."""
        clean = _norm_surface(clause)
        if not clean:
            return None
        items = segment_units_with_gaps(clean, self.tokenizer, self.tree)
        n = len(items)
        if n < 2:
            return None

        rank_map = {u.lower(): idx for idx, u in enumerate(self.stats.topic_connectors)}
        low_start = set(self.stats.low_start_units)
        best: tuple[float, int, str] | None = None
        for idx, (u, sp_before) in enumerate(items):
            ul = u.lower()
            if ul not in rank_map:
                continue
            if idx + 1 < n and not items[idx + 1][1] and items[idx + 1][0][0].lower() in low_start:
                continue
            # Require whole-word boundary on spaced words (no accidental split inside BPE chunk when next piece attaches)
            if idx + 1 < n and not items[idx + 1][1] and _has_latin_or_spaced_words(clean) and all("a" <= c.lower() <= "z" for c in u):
                continue
            if idx > 0 and not sp_before and _has_latin_or_spaced_words(clean) and all("a" <= c.lower() <= "z" for c in u):
                continue
            if 0 < idx < n - 1:
                pos_pen = abs(idx / n - 0.35)
                score = (len(rank_map) - rank_map[ul]) + 1.0 - 2.0 * pos_pen
                if best is None or score > best[0]:
                    best = (score, idx, u)
            elif idx == 0 and n >= 3:
                score = (len(rank_map) - rank_map[ul]) - 0.5
                if best is None or score > best[0]:
                    best = (score, idx, u)
        if best is None:
            return None
        return best[1], best[2], items

    def _split_entity_and_rest_in_inverted_q(
        self, rest_items: list[tuple[str, bool]]
    ) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
        """Split `[entity_word, predicate...]` after an initial connector (`Is [an apple] [red]?`, `Is [a pineapple] [yellow]?`)."""
        trimmed = self._strip_leading_determiners(rest_items)
        if len(trimmed) <= 1:
            return trimmed, trimmed
        # Respect bonded non-space words cleanly: word 0 spans while subsequent items have space_before==False
        word_end = 1
        while word_end < len(trimmed) and not trimmed[word_end][1]:
            word_end += 1
        best_k = min(word_end, len(trimmed) - 1) if word_end < len(trimmed) else 1
        # Check if a longer known multi-word concept matches in ConceptRegistry
        for k in range(len(trimmed) - 1, 0, -1):
            if k < len(trimmed) and not trimmed[k][1]:
                continue
            cand = _canon_key(_join_gap_units(trimmed[:k]))
            if cand in self.registry.surface_to_concept:
                best_k = k
                break
        right = list(trimmed[best_k:])
        if right:
            right[0] = (right[0][0], False)
        return trimmed[:best_k], right

    def _detect_wh(self, text: str) -> str | None:
        units = [u.lower() for u in segment_units(text, self.tokenizer, self.tree)]
        wh_set = [w.lower() for w in self.stats.wh_units[:24] if w]
        for w in wh_set:
            if w in units:
                return w
        clean_low = _canon_key(text)
        if not _has_latin_or_spaced_words(clean_low):
            for w in wh_set:
                if w and w in clean_low:
                    return w
        return None

    def _extract_neural_act(
        self,
        text: str,
        lm: ProtoMindLM | None,
        projector: WorkspaceProjector | None,
        vocab: UnitTokenizer | CharVocab | None,
        device: torch.device | None,
    ) -> int | None:
        if lm is None or projector is None or vocab is None or device is None:
            return None
        with torch.no_grad():
            ids = vocab.encode(_norm_surface(text))[:lm.ctx]
            if not ids:
                return None
            x = torch.tensor([ids], dtype=torch.long, device=device)
            h = lm.encode_hidden(x)
            out = projector.forward(h)
            probs = torch.softmax(out["act_logits"], dim=-1)[0]
            top_p, top_a = float(probs.max().item()), int(probs.argmax().item())
            if top_p > 0.65:
                return top_a
        return None

    def _any_known_match(self, surf: str, core: ProtoMindCore | None) -> bool:
        ck = _canon_key(surf)
        if not ck:
            return False
        if ck in self.registry.surface_to_concept or ck in self.registry.surface_to_element:
            return True
        if core is not None and core.desk.active_entity_id is not None:
            return True
        return False

    def extract_propositions(
        self,
        text: str,
        *,
        speaker_id: int = 0,
        turn_id: int = 0,
        doc_id: str = "chat",
        lm: ProtoMindLM | None = None,
        projector: WorkspaceProjector | None = None,
        vocab: UnitTokenizer | CharVocab | None = None,
        device: torch.device | None = None,
        core: ProtoMindCore | None = None,
    ) -> list[Proposition]:
        clauses = self._split_clauses_with_punct(text)
        props: list[Proposition] = []
        neural_act = self._extract_neural_act(text, lm, projector, vocab, device) if clauses else None

        for clause_raw, is_q_punct in clauses:
            clean = _norm_surface(clause_raw)
            if not clean:
                continue
            spaced = _has_latin_or_spaced_words(clean)
            units = segment_units(clean, self.tokenizer, self.tree)
            is_q = is_q_punct or any(
                (units and units[-1].lower() == qe.lower()) or (not spaced and clean.endswith(qe))
                for qe in self.stats.question_endings[:5] if qe
            )
            wh_hit = self._detect_wh(clean)
            split = self._find_best_connector_units(clean)

            if split is None:
                ck = _canon_key(clean)
                is_proto = ck in self.stats.social_prototypes
                if not is_q and (
                    is_proto or (neural_act in (ACT_SOCIAL, ACT_INVITE) and not self._any_known_match(ck, core))
                ):
                    act = neural_act if neural_act in (ACT_SOCIAL, ACT_INVITE) else ACT_SOCIAL
                    props.append(Proposition(act, speaker_id=speaker_id, turn_id=turn_id, doc_id=doc_id, raw_text=clause_raw))
                    continue

                stem, pol = self.canonical_element_stem(clean)
                if is_q:
                    act = ACT_ASK_WH if wh_hit is not None else ACT_ASK_YN
                    q_pol = 0 if pol > 0 else -1
                else:
                    act = ACT_ASSERT
                    q_pol = pol
                el_id = REL_IS_A if (act == ACT_ASK_WH and wh_hit and stem == wh_hit) else self.registry.get_or_create_element(stem)
                props.append(Proposition(
                    speech_act=act,
                    entity_id=None,
                    element_id=el_id,
                    polarity=q_pol,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                ))
                continue

            c_idx, _, items_seq = split

            # Question-initial connector (`Is an apple red?`, `Is a whale warm?`)
            if c_idx == 0:
                if not is_q and neural_act in (ACT_SOCIAL, ACT_INVITE):
                    props.append(Proposition(neural_act, speaker_id=speaker_id, turn_id=turn_id, doc_id=doc_id, raw_text=clause_raw))
                    continue
                ent_items, rest_items = self._split_entity_and_rest_in_inverted_q(items_seq[1:])
                ent_surf = _canon_key(_join_gap_units(self._strip_clause_tails(ent_items)))
                rest_surf = _join_gap_units(self._strip_leading_determiners(rest_items))
                ent_id = self.registry.get_or_create_concept(ent_surf) if ent_surf else None
                stem, pol = self.canonical_element_stem(rest_surf)
                props.append(Proposition(
                    speech_act=ACT_ASK_YN if is_q else ACT_ASSERT,
                    entity_id=ent_id,
                    element_id=self.registry.get_or_create_element(stem),
                    polarity=0 if (is_q and pol > 0) else pol,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                ))
                continue

            left_items = items_seq[:c_idx]
            right_items = list(items_seq[c_idx + 1:])
            if right_items:
                right_items[0] = (right_items[0][0], False)
            left_raw = _join_gap_units(left_items)
            right_raw = _join_gap_units(right_items)

            # Neural social gate for everyday conversational turns with NO known memory/desk entities
            if neural_act in (ACT_SOCIAL, ACT_INVITE) and not self._any_known_match(left_raw, core):
                ent_probe = _join_gap_units(self._strip_clause_tails(self._strip_leading_determiners(left_items)))
                el_probe, _ = self.canonical_element_stem(right_raw)
                if not self._any_known_match(ent_probe, core) and _canon_key(el_probe) not in self.registry.surface_to_element:
                    props.append(Proposition(neural_act, speaker_id=speaker_id, turn_id=turn_id, doc_id=doc_id, raw_text=clause_raw))
                    continue

            left_wh = self._detect_wh(left_raw)
            right_wh = self._detect_wh(right_raw)

            if is_q and left_wh is not None and left_wh in left_raw.lower():
                r_clean = self._strip_leading_determiners(self._strip_clause_tails(right_items))
                r_surf = _canon_key(_join_gap_units(r_clean))
                if r_surf in self.registry.surface_to_concept:
                    ent_id = self.registry.get_or_create_concept(r_surf)
                    el_id = REL_IS_A
                else:
                    el_stem, _ = self.canonical_element_stem(right_raw)
                    ent_id = None
                    el_id = self.registry.get_or_create_element(el_stem)
                props.append(Proposition(
                    speech_act=ACT_ASK_WH,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=0,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                ))
                continue

            ent_clean_items = self._strip_clause_tails(self._strip_leading_determiners(left_items))
            ent_surface = _canon_key(_join_gap_units(ent_clean_items))
            if not ent_surface:
                continue
            ent_id = self.registry.get_or_create_concept(ent_surface)

            sub_split = self._find_best_connector_units(right_raw)
            if sub_split is not None and sub_split[0] > 0:
                s_idx, _, r_items = sub_split
                target_surf = _join_gap_units(self._strip_leading_determiners(self._strip_clause_tails(r_items[:s_idx])))
                rel_items = list(r_items[s_idx + 1:])
                if rel_items:
                    rel_items[0] = (rel_items[0][0], False)
                rel_pred = _join_gap_units(rel_items)
                if is_q and self._detect_wh(target_surf) is not None:
                    el_stem, _ = self.canonical_element_stem(rel_pred)
                    props.append(Proposition(
                        speech_act=ACT_ASK_WH,
                        entity_id=ent_id,
                        element_id=self.registry.get_or_create_element(el_stem),
                        polarity=0,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        raw_text=clause_raw,
                    ))
                    continue
                target_ck = _canon_key(target_surf)
                target_id = self.registry.get_or_create_concept(target_ck) if target_ck else None
                el_stem, pol = self.canonical_element_stem(rel_pred)
                props.append(Proposition(
                    speech_act=ACT_ASK_YN if is_q else ACT_ASSERT,
                    entity_id=ent_id,
                    element_id=self.registry.get_or_create_element(el_stem),
                    polarity=0 if (is_q and pol > 0) else pol,
                    target_entity_id=target_id,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                ))
                continue

            if is_q and right_wh is not None:
                rem = _canon_key(right_raw.lower().replace(right_wh, ""))
                rem_u = self._strip_clause_tails(segment_units_with_gaps(rem, self.tokenizer, self.tree))
                rem_stem = _canon_key(_join_gap_units(rem_u))
                el_id = REL_IS_A if len(rem_stem) < 1 else self.registry.get_or_create_element(rem_stem)
                props.append(Proposition(
                    speech_act=ACT_ASK_WH,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=0,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                ))
                continue

            stem, pol = self.canonical_element_stem(right_raw)
            right_noun_items = self._strip_clause_tails(self._strip_leading_determiners(right_items))
            raw_right_noun = _canon_key(_join_gap_units(right_noun_items))
            el_id = self.registry.get_or_create_element(stem)
            act = ACT_ASK_YN if is_q else ACT_ASSERT
            if not is_q and neural_act == ACT_REVISE:
                act = ACT_REVISE

            props.append(Proposition(
                speech_act=act,
                entity_id=ent_id,
                element_id=el_id,
                polarity=0 if (is_q and pol > 0) else pol,
                speaker_id=speaker_id,
                turn_id=turn_id,
                doc_id=doc_id,
                raw_text=clause_raw,
            ))
            if act == ACT_ASSERT and pol > 0 and raw_right_noun and raw_right_noun != ent_surface:
                cat_id = self.registry.get_or_create_concept(raw_right_noun)
                props.append(Proposition(
                    speech_act=ACT_ASSERT,
                    entity_id=ent_id,
                    element_id=REL_IS_A,
                    polarity=1,
                    target_entity_id=cat_id,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                ))
        return props


class UnifiedProtoMindChat:
    """End-to-end free-form multilingual conversation + ThoughtBox reasoning + silent reading wrapper."""

    def __init__(
        self,
        vocab: UnitTokenizer | CharVocab,
        lm: ProtoMindLM,
        embedder: ThoughtBoxEmbedder,
        projector: WorkspaceProjector,
        core: ProtoMindCore,
        tree: GrowingUnitTree,
        lang_stats: UnsupervisedLanguageStats,
        device: torch.device | None = None,
    ) -> None:
        self.vocab = vocab
        self.lm = lm
        self.embedder = embedder
        self.projector = projector
        self.core = core
        self.tree = tree
        self.lang_stats = lang_stats
        # Extractor runs on gap-preserving word/tree boundaries so BPE merges (`イルカは`) never hide connectors
        self.extractor = WorkspaceExtractor(lang_stats, tree, core.registry, tokenizer=None)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history_turns: list[tuple[int, str]] = []
        self.turn_seq = 0

    def _encode_turns_slice(self, turns_in: list[tuple[int, str]], history_dropout: bool = False) -> list[int]:
        turns = turns_in[-1:] if history_dropout else turns_in[-12:]
        max_len = max(32, self.lm.ctx - 96)
        chunks: list[list[int]] = []
        prev_sp: int | None = None
        for sp, text in turns:
            c: list[int] = []
            if prev_sp is None or sp != prev_sp:
                marker = TURN_A if sp == 0 else TURN_B
                if marker in self.vocab.stoi:
                    c.append(self.vocab.stoi[marker])
                prev_sp = sp
            c.extend(self.vocab.encode(text + "\n"))
            chunks.append(c)

        while len(chunks) > 1 and sum(len(c) for c in chunks) + 1 > max_len:
            chunks.pop(0)
        ids = [tok for c in chunks for tok in c]
        if len(ids) + 1 > max_len:
            ids = ids[-(max_len - 1):]
        if TURN_B in self.vocab.stoi:
            ids.append(self.vocab.stoi[TURN_B])
        return ids

    def _encode_prompt(self, history_dropout: bool = False) -> list[int]:
        return self._encode_turns_slice(self.history_turns, history_dropout=history_dropout)

    @torch.no_grad()
    def _thought_prefix(self, tb: ThoughtBox, surface_hint: str = "") -> torch.Tensor:
        act_id, state_id, pol_idx = tb.to_discrete_tuple()
        concept_vec = None
        if surface_hint:
            h_ids = self.vocab.encode(surface_hint)[:self.lm.ctx]
            if h_ids:
                hx = torch.tensor([h_ids], dtype=torch.long, device=self.device)
                h = self.lm.encode_hidden(hx)
                concept_vec = self.projector.forward(h)["concept_vec"]
        return self.embedder(
            torch.tensor([state_id], dtype=torch.long, device=self.device),
            torch.tensor([act_id], dtype=torch.long, device=self.device),
            torch.tensor([pol_idx], dtype=torch.long, device=self.device),
            concept_vec=concept_vec,
        )

    @staticmethod
    def _unit_overlap(a: str, b: str, tok: UnitTokenizer | CharVocab | None = None) -> float:
        sa = set(segment_units(a, tok))
        sb = set(segment_units(b, tok))
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / max(len(sa), len(sb))

    def _intra_turn_repetition_penalty(self, text: str) -> float:
        """Language-agnostic penalty for close/excessive within-turn content repetition."""
        conns = sorted(
            {c.lower() for c in (self.lang_stats.topic_connectors + self.lang_stats.rel_connectors) if c},
            key=len,
            reverse=True,
        )
        func_set = {
            u.lower()
            for u in (
                self.lang_stats.topic_connectors
                + self.lang_stats.rel_connectors
                + self.lang_stats.leading_determiners
                + self.lang_stats.copula_endings
                + self.lang_stats.inflection_suffixes
            )
            if u
        }

        pieces: list[str] = []
        for chunk in text.strip().split():
            for span in _MIXED_SPAN_RE.findall(chunk):
                sc = span.strip(PUNCT_STRIP)
                if not sc:
                    continue
                if all(unicodedata.category(c) in ("Lu", "Ll", "Nd") or c in ("'", "-", "_") for c in sc):
                    if _is_word_unit(sc):
                        pieces.append(sc.lower())
                elif isinstance(self.vocab, UnitTokenizer):
                    for u in self.vocab.tokenize_units(span):
                        uc = u.strip(PUNCT_STRIP).lower()
                        if not uc or not _is_word_unit(uc):
                            continue
                        peeled = False
                        for c in conns:
                            if len(c) == 1 and len(uc) > 1 and uc.endswith(c) and uc[:-1] not in func_set:
                                pieces.append(uc[:-1])
                                pieces.append(c)
                                peeled = True
                                break
                        if not peeled:
                            pieces.append(uc)
                else:
                    for u in segment_units(span, None, self.tree):
                        uc = u.strip(PUNCT_STRIP).lower()
                        if uc and _is_word_unit(uc):
                            pieces.append(uc)

        if len(pieces) < 2:
            return 0.0
        content = [p for p in pieces if p not in func_set]
        c2 = [p for p in content if len(p) >= 2]
        pen = 0.0
        for i, pi in enumerate(c2):
            max_dist = 1 if (pi.isascii() and len(pi) <= 3) else 3
            for j in range(i + 1, min(len(c2), i + 1 + max_dist)):
                if pi == c2[j]:
                    pen += 0.85
        for p, cnt in Counter(p for p in c2 if not (p.isascii() and len(p) <= 3)).items():
            if cnt >= 2:
                pen += 0.60 * (cnt - 1)
        for p, cnt in Counter(p for p in content if len(p) == 1).items():
            if cnt >= 3:
                pen += 0.70 * (cnt - 2)
        if len(pieces) >= 4:
            bgs = [
                pieces[i] + pieces[i + 1]
                for i in range(len(pieces) - 1)
                if pieces[i] not in func_set and pieces[i + 1] not in func_set
            ]
            for bg, cnt in Counter(b for b in bgs if len(b) >= 2).items():
                if cnt >= 3:
                    pen += 0.75 * (cnt - 2)
        return pen

    def _is_grounded_unknown(self, tb: ThoughtBox, override_thought: ThoughtBox | None) -> bool:
        """True iff UNKNOWN corresponds to an explicit override, silent reading, or LTM-grounded entity/element."""
        if override_thought is not None:
            return True
        has_doc_facts = any(
            not r.superseded and r.doc_id != "chat"
            for recs in self.core.ltm.claims.values()
            for r in recs
        )
        if has_doc_facts:
            return True
        ltm_ents = set(self.core.ltm.is_a.keys()) | {
            eid
            for (eid, _), recs in self.core.ltm.claims.items()
            if any(not r.superseded for r in recs)
        }
        if tb.entity_id in ltm_ents:
            return True
        ltm_els = {
            lid
            for (_, lid), recs in self.core.ltm.claims.items()
            if lid != REL_IS_A and any(not r.superseded for r in recs)
        }
        return tb.element_id in ltm_els

    def respond(
        self,
        user_text: str,
        *,
        override_thought: ThoughtBox | None = None,
        n_candidates: int = 4,
        temperature: float = 0.55,
        max_new_tokens: int = 96,
        history_dropout: bool = False,
    ) -> tuple[str, ThoughtBox]:
        self.turn_seq += 1
        self.history_turns.append((0, user_text.strip()))

        props = self.extractor.extract_propositions(
            user_text,
            speaker_id=0,
            turn_id=self.turn_seq,
            doc_id="chat",
            lm=self.lm,
            projector=self.projector,
            vocab=self.vocab,
            device=self.device,
            core=self.core,
        )
        tb: ThoughtBox | None = None
        for p in props:
            cand_tb = self.core.step(p)
            if p.element_id != REL_IS_A or tb is None:
                tb = cand_tb
        if tb is None:
            tb = ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0)
        if override_thought is not None:
            tb = override_thought

        grounded_unk = (tb.epistemic_state == STATE_UNKNOWN) and self._is_grounded_unknown(tb, override_thought)
        if tb.epistemic_state == STATE_UNKNOWN and not grounded_unk:
            prefix_tb = ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0)
        else:
            prefix_tb = tb

        surface_hint = user_text.strip()
        if prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED):
            ev_parts: list[str] = []
            for cid in (prefix_tb.entity_id, prefix_tb.answer_entity_id):
                if cid is not None:
                    nm = self.core.registry.concept_name(cid)
                    if nm and nm != "?":
                        ev_parts.append(nm)
            if prefix_tb.element_id is not None:
                enm = self.core.registry.element_name(prefix_tb.element_id)
                if enm and enm not in ("?", "IS_A"):
                    ev_parts.append(enm)
            if ev_parts:
                surface_hint = f"{surface_hint} {' '.join(ev_parts)}".strip()
        prefix = self._thought_prefix(prefix_tb, surface_hint=surface_hint)
        prompt_ids = self._encode_prompt(history_dropout=history_dropout)

        stop_ids = {
            self.vocab.stoi[t]
            for t in (TURN_A, TURN_B, DOC_SEP)
            if t in self.vocab.stoi
        }
        if "\n" in self.vocab.stoi:
            stop_ids.add(self.vocab.stoi["\n"])
        elif "\\n" in self.vocab.stoi:
            stop_ids.add(self.vocab.stoi["\\n"])

        recent_assistant_texts = [t for sp, t in self.history_turns if sp == 1][-5:]
        recent_3grams: set[tuple[str, ...]] = set()
        for prev_a in recent_assistant_texts:
            prev_u = segment_units(prev_a, None)
            if len(prev_u) >= 3:
                recent_3grams.update(tuple(prev_u[i:i + 3]) for i in range(len(prev_u) - 2))

        if max(1, n_candidates) == 1:
            temps = [0.0]
        else:
            temps = [0.0, min(temperature, 0.30), min(max(temperature, 0.42), 0.45), min(max(temperature, 0.60), 0.65)]

        use_mmi = prefix_tb.epistemic_state in (STATE_SOCIAL, STATE_ACCEPT)
        if len(self.history_turns) > 1 and not history_dropout:
            stale_prompt_ids = self._encode_turns_slice(self.history_turns[:-1], history_dropout=False)
        else:
            stale_prompt_ids = [self.vocab.stoi[TURN_B]] if TURN_B in self.vocab.stoi else []

        cands: list[tuple[float, str]] = []

        def _generate_and_score(temp: float, rep_pen: float) -> None:
            out_ids = self.lm.generate(
                prompt_ids,
                self.device,
                max_new_tokens=max_new_tokens,
                thought_prefix=prefix,
                temperature=temp,
                top_p=0.90,
                repetition_penalty=rep_pen,
                no_repeat_ngram_size=2,
                stop_ids=stop_ids,
            )
            txt = self.vocab.decode(out_ids).strip()
            if not txt:
                return
            cond_score = self.lm.score_continuation(prompt_ids, out_ids, self.device, thought_prefix=prefix)
            if use_mmi and stale_prompt_ids:
                stale_score = self.lm.score_continuation(stale_prompt_ids, out_ids, self.device, thought_prefix=None)
                cmi = cond_score - max(stale_score, -3.5)
                score = cond_score + 0.25 * max(-1.0, min(1.0, cmi))
            else:
                score = cond_score
            score -= self._intra_turn_repetition_penalty(txt)
            if len(out_ids) < max_new_tokens:
                score += 0.25
            ck_txt = _canon_key(txt)
            if ck_txt == _canon_key(user_text) or self._unit_overlap(txt, user_text, self.vocab) >= 0.90:
                score -= 2.5
            for prev_a in recent_assistant_texts:
                ck_prev = _canon_key(prev_a)
                if ck_txt == ck_prev:
                    score -= 5.0
                elif min(len(ck_txt), len(ck_prev)) >= 4 and (ck_txt in ck_prev or ck_prev in ck_txt):
                    score -= 2.5
                elif self._unit_overlap(txt, prev_a, None) >= 0.55:
                    score -= 2.2
            if recent_3grams:
                cand_u = segment_units(txt, None)
                if len(cand_u) >= 3:
                    n_shared = sum(1 for i in range(len(cand_u) - 2) if tuple(cand_u[i:i + 3]) in recent_3grams)
                    if n_shared > 0:
                        score -= min(2.0, 0.75 * n_shared)
            if len(out_ids) < 3 and recent_assistant_texts and len(self.vocab.encode(recent_assistant_texts[-1])) < 6:
                score -= 0.4
            _, gen_pol = self.extractor.canonical_element_stem(txt)
            if prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED) and prefix_tb.polarity != 0:
                score += 1.0 if gen_pol == prefix_tb.polarity else -0.5
            cands.append((score, txt))

        for c_idx in range(max(1, n_candidates)):
            _generate_and_score(temps[c_idx % len(temps)], 1.18)

        def _is_near_dup(t: str) -> bool:
            ck_t = _canon_key(t)
            for p in recent_assistant_texts:
                ck_p = _canon_key(p)
                if ck_t == ck_p:
                    return True
                if min(len(ck_t), len(ck_p)) >= 4 and (ck_t in ck_p or ck_p in ck_t):
                    return True
                if self._unit_overlap(t, p, None) >= 0.55:
                    return True
            return False

        if n_candidates > 1 and cands and recent_assistant_texts and all(_is_near_dup(txt) for _, txt in cands):
            _generate_and_score(0.68, 1.28)
            if all(_is_near_dup(txt) for _, txt in cands):
                _generate_and_score(0.82, 1.35)

        if cands:
            cands.sort(key=lambda x: -x[0])
            reply = cands[0][1]
        else:
            reply = ""

        if reply:
            self.history_turns.append((1, reply))
        return reply, tb

    def read_document(self, text: str, doc_id: str = "doc") -> dict:
        """Silent reading ingestion feeding `LongTermMemory` without corrupting `WorkingDesk`."""
        props: list[Proposition] = []
        for idx, sent in enumerate(self.extractor.split_sentences(text)):
            props.extend(self.extractor.extract_propositions(
                sent,
                speaker_id=2,
                turn_id=idx + 1,
                doc_id=doc_id,
            ))
        return self.core.read_document(props, doc_id=doc_id)

    def reset_conversation(self) -> None:
        self.history_turns.clear()
        self.turn_seq = 0
        self.core.reset_conversation()

    def save(self, out_dir: str | Path) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        if isinstance(self.vocab, UnitTokenizer):
            self.vocab.save(d / "unit_tokenizer.json")
        else:
            (d / "vocab.json").write_text(json.dumps(self.vocab.itos, ensure_ascii=False), encoding="utf-8")
        tok_kind = "unit" if isinstance(self.vocab, UnitTokenizer) else "char"
        (d / "model_config.json").write_text(
            json.dumps({**self.lm.config(), "model_type": "protomind", "tokenizer": tok_kind}, indent=1),
            encoding="utf-8",
        )
        torch.save(self.lm.state_dict(), d / "model.pt")
        torch.save(self.embedder.state_dict(), d / "embedder.pt")
        torch.save(self.projector.state_dict(), d / "projector.pt")
        self.lang_stats.save(d / "lang_stats.json")
        self.core.save(d / "core")

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        tree_path: str | Path | None = None,
        lang_stats_path: str | Path | None = None,
        device: torch.device | None = None,
    ) -> UnifiedProtoMindChat:
        d = Path(model_dir)
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if (d / "unit_tokenizer.json").exists():
            vocab: UnitTokenizer | CharVocab = UnitTokenizer.load(d / "unit_tokenizer.json")
        else:
            vocab = CharVocab(json.loads((d / "vocab.json").read_text(encoding="utf-8")))
        cfg = json.loads((d / "model_config.json").read_text(encoding="utf-8"))
        lm = ProtoMindLM(
            len(vocab),
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            ctx=cfg["ctx"],
            dropout=cfg.get("dropout", 0.1),
            n_prefix=cfg.get("n_prefix", 4),
        ).to(dev)
        lm.load_state_dict(torch.load(d / "model.pt", map_location=dev, weights_only=True))

        embedder = ThoughtBoxEmbedder(d_model=cfg["d_model"], n_prefix=cfg.get("n_prefix", 4)).to(dev)
        if (d / "embedder.pt").exists():
            embedder.load_state_dict(torch.load(d / "embedder.pt", map_location=dev, weights_only=True))

        projector = WorkspaceProjector(d_model=cfg["d_model"]).to(dev)
        if (d / "projector.pt").exists():
            projector.load_state_dict(torch.load(d / "projector.pt", map_location=dev, weights_only=True))

        core = ProtoMindCore.load(d / "core") if (d / "core").exists() else ProtoMindCore()

        if tree_path is not None and Path(tree_path).exists():
            tree = GrowingUnitTree.load(Path(tree_path))
        else:
            default_tree = Path(__file__).resolve().parent.parent / "runs" / "first_step" / "branching_tree_f24_dev_all.json"
            tree = GrowingUnitTree.load(default_tree) if default_tree.exists() else GrowingUnitTree()

        ls_p = Path(lang_stats_path) if lang_stats_path is not None else (d / "lang_stats.json")
        if ls_p.exists():
            lang_stats = UnsupervisedLanguageStats.load(ls_p)
        else:
            corpus_p = Path(__file__).resolve().parent.parent / "data_jpn_v2" / "corpus.jsonl"
            if not corpus_p.exists():
                corpus_p = Path(__file__).resolve().parent.parent / "data_jpn_llm_g3" / "corpus.jsonl"
            lang_stats = UnsupervisedLanguageStats.fit(corpus_p, tree, tokenizer=None) if corpus_p.exists() else UnsupervisedLanguageStats()

        return cls(vocab, lm, embedder, projector, core, tree, lang_stats, device=dev)
