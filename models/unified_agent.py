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
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import torch

from models.branching_units import GrowingUnitTree
from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
from models.concept_jepa import ConceptJEPA
from models.conceptual_loop import MetacognitiveController, ProvenanceTrace, TensionVector
from models.neural_extractor import NeuralWorkspaceExtractor
from models.protomind_core import (
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_INVITE,
    ACT_REVISE,
    ACT_SOCIAL,
    DESK_ANSWER,
    DESK_CONFLICT,
    DESK_EMPTY,
    DESK_INQUIRY,
    DESK_REVISED,
    LAYER_EPISODIC,
    LAYER_KNOWLEDGE,
    LAYER_PERSONALITY,
    REL_IS_A,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_SOCIAL,
    STATE_UNKNOWN,
    UNKNOWN_NONE,
    ConceptRegistry,
    Proposition,
    ProtoMindCore,
    ThoughtBox,
)
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
from models.unit_tokenizer import UnitTokenizer

AnySubwordTokenizer = UnitTokenizer | MinimalSubstitutionTokenizer


def _is_subword_tokenizer(tok: object) -> bool:
    return isinstance(tok, (UnitTokenizer, MinimalSubstitutionTokenizer))

def _is_cased_or_digit_word_char(ch: str) -> bool:
    return unicodedata.category(ch) in ("Lu", "Ll", "Nd") or ch in ("'", "-", "_")


def _iter_script_tokens(chunk: str) -> list[str]:
    out: list[str] = []
    i, n = 0, len(chunk)
    while i < n:
        ch = chunk[i]
        if _is_cased_or_digit_word_char(ch):
            j = i + 1
            while j < n and _is_cased_or_digit_word_char(chunk[j]):
                j += 1
            out.append(chunk[i:j])
            i = j
        else:
            if not ch.isspace():
                out.append(ch)
            i += 1
    return out


def _iter_mixed_spans(chunk: str) -> list[str]:
    out: list[str] = []
    i, n = 0, len(chunk)
    while i < n:
        ch = chunk[i]
        if ch.isspace():
            i += 1
            continue
        if _is_cased_or_digit_word_char(ch):
            j = i + 1
            while j < n and _is_cased_or_digit_word_char(chunk[j]):
                j += 1
            out.append(chunk[i:j])
            i = j
        elif ch == "-":
            i += 1
        else:
            j = i + 1
            while (
                j < n
                and not chunk[j].isspace()
                and chunk[j] != "-"
                and not _is_cased_or_digit_word_char(chunk[j])
            ):
                j += 1
            out.append(chunk[i:j])
            i = j
    return out


@lru_cache(maxsize=16384)
def _is_punct_or_space(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def _strip_punct(s: str) -> str:
    i, j = 0, len(s)
    while i < j and _is_punct_or_space(s[i]):
        i += 1
    while j > i and _is_punct_or_space(s[j - 1]):
        j -= 1
    return s[i:j]


def _is_sentence_terminator(ch: str, terminators: frozenset[str] | set[str] | None = None) -> bool:
    if ch == "\n":
        return True
    if terminators:
        return ch in terminators
    if not unicodedata.category(ch).startswith("P"):
        return False
    if unicodedata.normalize("NFKC", ch) in (".", "!", "?"):
        return True
    nm = unicodedata.name(ch, "")
    return "FULL STOP" in nm or "EXCLAMATION MARK" in nm


def _is_clause_separator(ch: str, separators: frozenset[str] | set[str] | None = None) -> bool:
    if separators:
        return ch in separators
    if not unicodedata.category(ch).startswith("P"):
        return False
    if unicodedata.normalize("NFKC", ch) in (",", ":", ";"):
        return True
    nm = unicodedata.name(ch, "")
    return any(k in nm for k in ("COMMA", "COLON", "SEMICOLON", "EM DASH", "HORIZONTAL BAR"))


def _split_sentences_raw(
    text: str,
    terminators: frozenset[str] | set[str] | None = None,
) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    n = len(text)
    for idx, ch in enumerate(text):
        is_inner_dot = (ch == "." and idx + 1 < n and not _is_punct_or_space(text[idx + 1]))
        if _is_sentence_terminator(ch, terminators) and not is_inner_dot:
            seg = "".join(buf).strip()
            if seg:
                out.append(seg)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


_CLOSE_PUNCT = frozenset({'"', "'", ")", "]", "}"})


def _is_closing_punct(ch: str) -> bool:
    return ch in _CLOSE_PUNCT or unicodedata.category(ch) in ("Pe", "Pf")


def _split_sentences_keep_punct(
    text: str,
    terminators: frozenset[str] | set[str] | None = None,
) -> list[str]:
    """Split text into sentences preserving terminal and closing punctuation."""
    out: list[str] = []
    buf: list[str] = []
    n = len(text)
    pending_flush = False
    for idx, ch in enumerate(text):
        if pending_flush:
            if _is_closing_punct(ch) or _is_sentence_terminator(ch, terminators):
                buf.append(ch)
                continue
            seg = "".join(buf).strip()
            if _strip_punct(seg):
                out.append(seg)
            buf = []
            pending_flush = False
        buf.append(ch)
        is_inner_dot = (ch == "." and idx + 1 < n and not _is_punct_or_space(text[idx + 1]))
        if _is_sentence_terminator(ch, terminators) and not is_inner_dot:
            pending_flush = True
    tail = "".join(buf).strip()
    if _strip_punct(tail):
        out.append(tail)
    return out


def _attach_sentence_context(props: list[Proposition], text: str) -> None:
    """Give every proposition the whole sentence its clause came from (read by the atomic matcher)."""
    sents = _split_sentences_keep_punct(text) or [text.strip()]
    for p in props:
        if (p.context_text or "").strip():
            continue
        raw = (p.raw_text or "").strip()
        if not raw:
            continue
        core_raw = _strip_punct(raw)
        host = next((s for s in sents if raw in s), None)
        if host is None and core_raw:
            host = next((s for s in sents if core_raw in s), None)
        p.context_text = host or raw


def _split_clauses_raw(
    text: str,
    separators: frozenset[str] | set[str] | None = None,
) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        if _is_clause_separator(ch, separators):
            seg = "".join(buf).strip()
            if seg:
                out.append(seg)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def _norm_surface(s: str) -> str:
    return _strip_punct(re.sub(r"\s+", " ", s))


def _canon_key(s: str) -> str:
    return unicodedata.normalize("NFKC", _norm_surface(s)).lower()


def _is_word_unit(u: str) -> bool:
    if not u or u.isspace():
        return False
    if any(_is_punct_or_space(ch) for ch in u):
        return False
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in u)


def _surface_in_text(surf: str, ck_text: str) -> bool:
    """Language-agnostic presence check honoring word boundaries on ASCII tokens and substring on unspaced text."""
    if not surf or not ck_text:
        return False
    if surf.isascii() and surf.isalnum():
        return re.search(r"(?<![a-z0-9])" + re.escape(surf), ck_text) is not None
    return surf in ck_text


def _resolve_thought_slot_strings(tb: ThoughtBox, registry: ConceptRegistry) -> tuple[str, str]:
    """Extract surface strings for ThoughtBox entity and element/category slots."""
    ent_parts: list[str] = []
    if tb.entity_id is not None:
        nm = registry.concept_name(tb.entity_id)
        if nm and nm != "?":
            ent_parts.append(nm)
    if tb.candidate_concept_id is not None:
        cnm = registry.concept_name(tb.candidate_concept_id)
        if cnm and cnm != "?" and cnm not in ent_parts:
            ent_parts.append(cnm)
    ent_str = " ".join(ent_parts).strip()

    el_str = ""
    if tb.loop_chain_elements:
        chain_parts: list[str] = []
        seen_cp: set[str] = set()
        for ce_id, _ in list(tb.loop_chain_elements) + list(tb.loop_dual_elements):
            csurf = registry.element_surface(ce_id) or registry.element_name(ce_id)
            if csurf and csurf not in ("?", "IS_A") and csurf not in seen_cp:
                seen_cp.add(csurf)
                chain_parts.append(csurf)
        if chain_parts:
            el_str = " ".join(chain_parts)
    elif tb.element_id == REL_IS_A and tb.answer_entity_id is not None:
        anm = registry.concept_name(tb.answer_entity_id)
        if anm and anm != "?":
            el_str = anm
    elif tb.element_id is not None:
        if tb.surface_element and tb.surface_element not in ("?", "IS_A"):
            el_str = tb.surface_element
        else:
            esurf = registry.element_surface(tb.element_id)
            if esurf and esurf not in ("?", "IS_A"):
                el_str = esurf
            else:
                enm = registry.element_name(tb.element_id)
                if enm and enm not in ("?", "IS_A"):
                    el_str = enm
        if tb.answer_entity_id is not None:
            anm = registry.concept_name(tb.answer_entity_id)
            if anm and anm != "?" and anm.lower() not in el_str.lower():
                el_str = f"{anm} {el_str}".strip()
    elif tb.unknown_kind in ("unverified_identity", "unresolved_difference", "invalid_inference") and tb.inquiry_element_id is not None:
        isurf = registry.element_surface(tb.inquiry_element_id)
        if isurf and isurf not in ("?", "IS_A"):
            el_str = isurf
        else:
            inm = registry.element_name(tb.inquiry_element_id)
            if inm and inm not in ("?", "IS_A"):
                el_str = inm
    return ent_str, el_str


def build_workspace_copy_ids(
    tb: ThoughtBox,
    registry: ConceptRegistry,
    vocab: AnySubwordTokenizer | CharVocab,
    *,
    max_tokens: int = 32,
    stop_ids: set[int] | None = None,
    ws_tok_ids: set[int] | None = None,
) -> list[int]:
    """Collect language-agnostic vocabulary token IDs for active ThoughtBox slots.

    Returns an empty list for `STATE_UNKNOWN` / `STATE_SOCIAL` so Pointer-Generator
    generation has zero factual workspace tokens to copy when epistemic evidence is absent.
    """
    if tb.epistemic_state not in (STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY, STATE_REVISED):
        return []
    stop_s = stop_ids or set()
    ws_s = ws_tok_ids or set()

    raw_surfaces: list[str] = []
    ent_str, el_str = _resolve_thought_slot_strings(tb, registry)
    for s in (ent_str, el_str):
        if s and s not in ("?", "IS_A"):
            raw_surfaces.append(s)
    if tb.answer_entity_id is not None:
        anm = registry.concept_name(tb.answer_entity_id)
        if anm and anm != "?":
            raw_surfaces.append(anm)
    if tb.element_id is not None and tb.element_id != REL_IS_A:
        esurf = registry.element_surface(tb.element_id) or registry.element_name(tb.element_id)
        if esurf and esurf not in ("?", "IS_A"):
            raw_surfaces.append(esurf)
    for ce_id, _ in list(tb.loop_chain_elements) + list(tb.loop_dual_elements):
        csurf = registry.element_surface(ce_id) or registry.element_name(ce_id)
        if csurf and csurf not in ("?", "IS_A"):
            raw_surfaces.append(csurf)

    # Expand both full phrases and space-delimited chunks + leading-space variants uniformly.
    variants: list[str] = []
    seen_str: set[str] = set()
    for surf in raw_surfaces:
        # NOTE(interim Stage 2A): whitespace-delimiter check; to be replaced in Stage 2B by learned contextual extraction.
        parts = [surf] + ([w for w in surf.split() if w] if " " in surf else [])
        for part in parts:
            clean_p = part.strip()
            if not clean_p or clean_p in ("?", "IS_A"):
                continue
            for v in (clean_p, " " + clean_p):
                if v not in seen_str:
                    seen_str.add(v)
                    variants.append(v)

    copy_ids: list[int] = []
    seen_ids: set[int] = set()
    for v in variants:
        for tid in vocab.encode(v):
            if tid in stop_s or tid in ws_s or tid in seen_ids:
                continue
            seen_ids.add(tid)
            copy_ids.append(int(tid))
            if len(copy_ids) >= max_tokens:
                return copy_ids
    return copy_ids


def select_turn_focus_tbs(
    props: list[Proposition],
    step_tbs: list[ThoughtBox],
    *,
    user_text: str = "",
) -> tuple[ThoughtBox | None, bool, list[ThoughtBox]]:
    """Scope turn ThoughtBox focus to query clauses when present so prior assertions do not hijack unrelated questions."""
    if not props or not step_tbs:
        return None, False, []
    n = min(len(props), len(step_tbs))
    q_idxs = [i for i in range(n) if props[i].speech_act in (ACT_ASK_YN, ACT_ASK_WH)]
    cand_indices = q_idxs if q_idxs else list(range(n))
    if q_idxs and any(step_tbs[i].epistemic_state == STATE_CONTRADICTORY for i in range(n)):
        if not any(step_tbs[i].has_desk_evidence() for i in q_idxs):
            sents_u = _split_sentences_keep_punct(user_text.strip()) if user_text.strip() else []
            last_sent = sents_u[-1] if sents_u else ""
            bare_tag_q = all(props[i].speech_act == ACT_ASK_YN and props[i].entity_id is None for i in q_idxs)
            con_idxs = [
                i
                for i in range(n)
                if step_tbs[i].epistemic_state == STATE_CONTRADICTORY
                and (bare_tag_q or not last_sent or (props[i].raw_text and props[i].raw_text in last_sent))
            ]
        else:
            con_idxs = []
        same_fact_con = [
            c
            for c in range(n)
            if step_tbs[c].epistemic_state == STATE_CONTRADICTORY
            and step_tbs[c].entity_id is not None
            and step_tbs[c].element_id is not None
            and any(
                props[q].speech_act == ACT_ASK_YN
                and step_tbs[q].entity_id == step_tbs[c].entity_id
                and step_tbs[q].element_id == step_tbs[c].element_id
                and (
                    step_tbs[c].element_id != REL_IS_A
                    or step_tbs[q].answer_entity_id == step_tbs[c].answer_entity_id
                )
                for q in q_idxs
            )
        ]
        merged_con = list(dict.fromkeys(con_idxs + same_fact_con))
        if merged_con:
            cand_indices = list(dict.fromkeys(cand_indices + merged_con))
    active_tbs = [step_tbs[i] for i in cand_indices if step_tbs[i].has_desk_evidence()]

    _state_priority = {
        STATE_CONTRADICTORY: 5,
        STATE_REVISED: 4,
        STATE_DERIVED: 3,
        STATE_KNOWN: 3,
        STATE_UNKNOWN: 1,
        STATE_ACCEPT: 0,
        STATE_SOCIAL: 0,
    }
    primary_tb: ThoughtBox | None = None
    primary_had_ent = False
    primary_rank: tuple[int, int, int] = (-1, -1, -1)
    for i in cand_indices:
        p = props[i]
        cand_tb = step_tbs[i]
        has_ev = cand_tb.has_desk_evidence() or cand_tb.speech_act == ACT_REVISE
        pri = _state_priority.get(cand_tb.epistemic_state, 0)
        if (
            cand_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY, STATE_REVISED)
            and not has_ev
            and cand_tb.epistemic_state != STATE_CONTRADICTORY
        ):
            pri = 1
        cand_rank = (pri, 1 if has_ev else 0, 1 if p.element_id != REL_IS_A else 0)
        if primary_tb is None or cand_rank > primary_rank:
            primary_tb = cand_tb
            primary_had_ent = p.entity_id is not None
            primary_rank = cand_rank
    return primary_tb, primary_had_ent, active_tbs


def _select_speech_question(
    user_text: str,
    props: Sequence[Proposition],
    step_tbs: Sequence[ThoughtBox],
    tb: ThoughtBox,
) -> str:
    """Pass the winning ACT_ASK_YN proposition's source user sentence to SpeechRealizer."""
    if tb.speech_act == ACT_ASK_YN:
        sents = _split_sentences_keep_punct(user_text) or [user_text.strip()]
        q_sents = [s for s in sents if s.rstrip().endswith(("?", "？"))]
        for p, stb in zip(props, step_tbs):
            if stb is tb:
                raw = (p.raw_text or "").strip()
                if raw:
                    core_raw = _strip_punct(raw)
                    host = next((s for s in q_sents if raw in s), None)
                    if host is None and core_raw:
                        host = next((s for s in q_sents if core_raw in s), None)
                    if host is None:
                        host = next((s for s in sents if raw in s), None)
                    if host is None and core_raw:
                        host = next((s for s in sents if core_raw in s), None)
                    return (host or raw).strip()
                break
    return user_text


def _has_latin_or_spaced_words(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    has_non_ascii_alpha = any((not ch.isascii()) and ch.isalpha() for ch in s)
    if " " in s:
        if not has_non_ascii_alpha:
            return True
        chunks = s.split()
        has_adj_ascii = any(
            any(ch.isascii() and ch.isalpha() for ch in chunks[i])
            and any(ch.isascii() and ch.isalpha() for ch in chunks[i + 1])
            for i in range(len(chunks) - 1)
        )
        has_adj_non_ascii = any(
            any((not ch.isascii()) and ch.isalpha() for ch in chunks[i])
            and any((not ch.isascii()) and ch.isalpha() for ch in chunks[i + 1])
            for i in range(len(chunks) - 1)
        )
        return has_adj_ascii or has_adj_non_ascii
    return (not has_non_ascii_alpha) and any(ch.isascii() and ch.isalpha() for ch in s)


def segment_units_with_gaps(
    text: str,
    tokenizer: AnySubwordTokenizer | CharVocab | None = None,
    tree: GrowingUnitTree | None = None,
) -> list[tuple[str, bool]]:
    """Segment `text` into `(unit, space_before_unit)` preserving intra-word bonding cleanly."""
    cleaned = _norm_surface(text)
    if not cleaned:
        return []

    known_by_first: dict[str, list[str]] = {}
    if not _is_subword_tokenizer(tokenizer) and tree is not None:
        cached = getattr(tree, "_cached_known_multi", None)
        cached_map = getattr(tree, "_cached_known_by_first", None)
        if cached is None or cached_map is None:
            raw_u = set(tree.phi_right) | set(tree.phi_left) | set(tree.id_to_unit)
            cached = sorted((u for u in raw_u if 2 <= len(u) <= 8 and _is_word_unit(u)), key=len, reverse=True)[:400]
            by_first: dict[str, list[str]] = defaultdict(list)
            for u in cached:
                by_first[u[0]].append(u)
            tree._cached_known_multi = cached  # type: ignore[attr-defined]
            tree._cached_known_by_first = dict(by_first)  # type: ignore[attr-defined]
            cached_map = tree._cached_known_by_first  # type: ignore[attr-defined]
        known_by_first = cached_map

    out: list[tuple[str, bool]] = []
    is_spaced_script = _has_latin_or_spaced_words(cleaned)
    chunks = cleaned.split()
    for ch_idx, chunk in enumerate(chunks):
        need_sp = ch_idx > 0
        if _is_subword_tokenizer(tokenizer):
            raw_units = tokenizer.tokenize_units(chunk)  # type: ignore[union-attr]
            for ui, u in enumerate(raw_units):
                u_c = _strip_punct(u)
                if u_c:
                    out.append((u_c, need_sp))
                    need_sp = False
                elif (
                    u in ("-", ".")
                    and out
                    and not need_sp
                    and out[-1][0][-1].isalnum()
                    and ui + 1 < len(raw_units)
                    and (nxt_c := _strip_punct(raw_units[ui + 1]))
                    and nxt_c[0].isalnum()
                ):
                    out.append((u, False))
                elif u not in ("'", "’") and out and is_spaced_script:
                    need_sp = True
            continue

        for tok in _iter_script_tokens(chunk):
            tc = _strip_punct(tok)
            if not tc:
                continue
            if all(unicodedata.category(c) in ("Lu", "Ll", "Nd") or c in ("'", "-", "_") for c in tc):
                out.append((tc, need_sp))
                need_sp = False
            elif known_by_first:
                i = 0
                n = len(tc)
                while i < n:
                    ch_i = tc[i]
                    matched = None
                    cands_km = known_by_first.get(ch_i)
                    if cands_km:
                        for km in cands_km:
                            if tc.startswith(km, i):
                                matched = km
                                break
                    if matched is not None:
                        out.append((matched, need_sp))
                        i += len(matched)
                    else:
                        out.append((ch_i, need_sp))
                        i += 1
                    need_sp = False
            else:
                for ch in tc:
                    out.append((ch, need_sp))
                    need_sp = False
    return out


def segment_units(
    text: str,
    tokenizer: AnySubwordTokenizer | CharVocab | None = None,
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
    bound_neg_units: list[str] = field(default_factory=list)
    neg_base: str = ""
    inflection_suffixes: list[str] = field(default_factory=list)
    copula_endings: list[str] = field(default_factory=list)
    wh_units: list[str] = field(default_factory=list)
    question_endings: list[str] = field(default_factory=list)
    social_prototypes: list[str] = field(default_factory=list)
    leading_determiners: list[str] = field(default_factory=list)
    low_start_units: list[str] = field(default_factory=list)
    discourse_openers: list[str] = field(default_factory=list)
    clause_conjunctions: list[str] = field(default_factory=list)
    clause_final_linkers: list[str] = field(default_factory=list)
    anaphoric_pronouns: list[str] = field(default_factory=list)
    question_terminators: list[str] = field(default_factory=list)
    sentence_terminators: list[str] = field(default_factory=list)
    clause_separators: list[str] = field(default_factory=list)

    def question_terminators_set(self) -> set[str]:
        return set(self.question_terminators) | {
            q for q in self.question_endings if len(q) == 1 and unicodedata.category(q).startswith("P")
        }

    def sentence_terminators_set(self) -> set[str]:
        return set(self.sentence_terminators) | self.question_terminators_set()

    def clause_separators_set(self) -> set[str]:
        return set(self.clause_separators)

    def is_question_terminator(self, ch: str) -> bool:
        if not ch or not unicodedata.category(ch).startswith("P"):
            return False
        qset = self.question_terminators_set()
        if qset:
            if ch in qset:
                return True
            ch_n = unicodedata.normalize("NFKC", ch)
            return any(unicodedata.normalize("NFKC", q) == ch_n for q in qset)
        return unicodedata.normalize("NFKC", ch) == "?"

    def ends_with_question(self, s: str) -> bool:
        rs = s.rstrip()
        return bool(rs) and self.is_question_terminator(rs[-1])

    def discover_punctuation_roles(
        self,
        lines: Iterable[str],
        dialogues: Iterable[Iterable[str]] = (),
    ) -> None:
        """Unsupervisedly partition Po punctuation into sentence terminators, question terminators, and clause separators."""
        all_lines = [str(ln).strip() for ln in lines if str(ln).strip()]
        if not all_lines:
            return
        if len(all_lines) > 60000:
            n_all = len(all_lines)
            sample = [all_lines[(i * n_all) // 60000] for i in range(60000)]
        else:
            sample = all_lines
        quotes = {"'", '"', "’", "‘", "”", "“"}
        po_tot: Counter[str] = Counter()
        po_le: Counter[str] = Counter()
        b_sp: Counter[str] = Counter()
        a_sp: Counter[str] = Counter()
        wl: Counter[str] = Counter()
        wr: Counter[str] = Counter()
        l_char: dict[str, Counter[str]] = defaultdict(Counter)
        r_char: dict[str, Counter[str]] = defaultdict(Counter)
        last_idx: dict[str, int] = {}
        gap_sum: Counter[str] = Counter()
        gap_cnt: Counter[str] = Counter()

        for s in sample:
            n = len(s)
            last_idx.clear()
            for i, ch in enumerate(s):
                if unicodedata.category(ch) != "Po" or ch in quotes:
                    continue
                is_inner_dot = (
                    ch == "."
                    and i + 1 < n
                    and not s[i + 1].isspace()
                    and not unicodedata.category(s[i + 1]).startswith("P")
                )
                if is_inner_dot:
                    continue
                po_tot[ch] += 1
                tail_s = s[i + 1 :].strip()
                if not tail_s or all(_is_closing_punct(c) or c.isspace() for c in tail_s):
                    po_le[ch] += 1
                if i > 0 and s[i - 1].isspace():
                    b_sp[ch] += 1
                if i + 1 < n and s[i + 1].isspace():
                    a_sp[ch] += 1
                if i > 0 and unicodedata.category(s[i - 1])[0] in ("L", "N"):
                    wl[ch] += 1
                if i + 1 < n and unicodedata.category(s[i + 1])[0] in ("L", "N", "Z"):
                    wr[ch] += 1
                if i > 0 and i + 1 < n:
                    l_char[ch][s[i - 1]] += 1
                    r_char[ch][s[i + 1]] += 1
                if ch in last_idx:
                    gap_sum[ch] += i - last_idx[ch] - 1
                    gap_cnt[ch] += 1
                last_idx[ch] = i

        if not po_tot:
            return
        max_po = max(po_tot.values())
        min_term = max(2, int(0.003 * max_po))
        sent_terms = [ch for ch, c in po_tot.most_common() if c >= min_term and (po_le[ch] / c) >= 0.20]
        term_set = set(sent_terms)
        min_sep = max(2, int(0.002 * max_po))

        def _char_entropy(cnt: Counter[str]) -> float:
            tot_e = sum(cnt.values())
            if tot_e <= 0:
                return 0.0
            return -sum((v / tot_e) * math.log(v / tot_e) for v in cnt.values() if v > 0)

        clause_seps: list[str] = []
        for ch, c in po_tot.most_common():
            if not (
                c >= min_sep
                and ch not in term_set
                and (po_le[ch] / c) < 0.10
                and (b_sp[ch] / c) <= 0.15
                and (wl[ch] / c) >= 0.70
                and (wr[ch] / c) >= 0.80
                and not (gap_cnt[ch] >= 20 and (gap_sum[ch] / max(1, gap_cnt[ch])) < 5.0)
            ):
                continue
            a_sp_r = a_sp[ch] / c
            hl = _char_entropy(l_char[ch])
            hr = _char_entropy(r_char[ch])
            if a_sp_r >= 0.08 or (len(all_lines) < 200) or (hl <= 4.30 and hr >= hl + 0.85):
                clause_seps.append(ch)

        p_diff: Counter[str] = Counter()
        p_same: Counter[str] = Counter()
        multi_cnt: Counter[str] = Counter()
        sent_occ: Counter[str] = Counter()
        spaced_occ: Counter[str] = Counter()

        def _sent_terms_in_line(txt: str) -> list[str]:
            found: list[str] = []
            nn = len(txt)
            for idx_c, ch_c in enumerate(txt):
                is_inner = (
                    ch_c == "."
                    and idx_c + 1 < nn
                    and not txt[idx_c + 1].isspace()
                    and not unicodedata.category(txt[idx_c + 1]).startswith("P")
                )
                if ch_c in term_set and not is_inner:
                    found.append(ch_c)
            return found

        def _last_term_of_turn(txt: str) -> str:
            ts = txt.strip()
            while ts and _is_closing_punct(ts[-1]):
                ts = ts[:-1].rstrip()
            return ts[-1] if (ts and ts[-1] in term_set) else ""

        for s in sample:
            seq_t = _sent_terms_in_line(s)
            has_sp = " " in s
            is_mul = len(seq_t) >= 2
            for ch_s in seq_t:
                sent_occ[ch_s] += 1
                if is_mul:
                    multi_cnt[ch_s] += 1
                if has_sp:
                    spaced_occ[ch_s] += 1
            for k in range(len(seq_t) - 1):
                c1, c2 = seq_t[k], seq_t[k + 1]
                if c1 == c2:
                    p_same[c1] += 1
                else:
                    p_diff[c1] += 1

        for dlg in dialogues:
            turns_clean = [str(t).strip() for t in dlg if str(t).strip()]
            for i in range(len(turns_clean) - 1):
                c1 = _last_term_of_turn(turns_clean[i])
                c2 = _last_term_of_turn(turns_clean[i + 1])
                if c1 and c2:
                    if c1 == c2:
                        p_same[c1] += 1
                    else:
                        p_diff[c1] += 1

        # Script/width-bucket dominant terminator (compare multi-sentence chaining within comparable width bucket)
        def _is_wide_ch(ch_w: str) -> bool:
            return unicodedata.east_asian_width(ch_w) in ("W", "F")

        dom_by_wide: dict[bool, str] = {}
        for ch in sent_terms:
            wb = _is_wide_ch(ch)
            if wb not in dom_by_wide:
                dom_by_wide[wb] = ch

        max_term_cnt = max((po_tot[c] for c in sent_terms), default=0)
        dom_term = sent_terms[0] if sent_terms else ""
        dom_diff = (p_diff[dom_term] / max(1, p_diff[dom_term] + p_same[dom_term])) if dom_term else 0.0
        q_terms: list[str] = []
        for ch in sent_terms:
            le_r = po_le[ch] / max(1, po_tot[ch])
            diff_r = p_diff[ch] / max(1, p_diff[ch] + p_same[ch])
            mul_r = multi_cnt[ch] / max(1, sent_occ[ch])
            dom_w = dom_by_wide.get(_is_wide_ch(ch), dom_term)
            dom_mul_r = multi_cnt[dom_w] / max(1, sent_occ[dom_w]) if dom_w else 0.0
            excess_multi = (ch != dom_w and dom_mul_r > 0.0 and mul_r > 2.0 * dom_mul_r)
            if le_r >= 0.78 and diff_r >= 0.65 and not excess_multi:
                q_terms.append(ch)
            elif (
                dom_term
                and ch != dom_term
                and le_r >= 0.78
                and diff_r >= 0.25
                and diff_r >= 3.0 * dom_diff
                and po_tot[ch] < 0.35 * max_term_cnt
                and not excess_multi
            ):
                q_terms.append(ch)

        self.sentence_terminators = sent_terms
        self.clause_separators = [
            ch for ch in clause_seps if not (not q_terms and self.is_question_terminator(ch))
        ]
        if q_terms:
            self.question_terminators = q_terms
        else:
            fallback_q = [ch for ch in po_tot if ch not in term_set and self.is_question_terminator(ch)]
            if fallback_q:
                self.sentence_terminators = sent_terms + fallback_q
                self.question_terminators = fallback_q

    def _clauses_with_q(self, line_txt: str) -> list[tuple[str, bool]]:
        term_set = self.sentence_terminators_set() or None
        sep_set = self.clause_separators_set() or None
        sents: list[tuple[str, bool]] = []
        buf: list[str] = []
        n_ln = len(line_txt)
        for idx_ch, ch in enumerate(line_txt):
            is_inner_dot = (ch == "." and idx_ch + 1 < n_ln and not _is_punct_or_space(line_txt[idx_ch + 1]))
            if (_is_sentence_terminator(ch, term_set) or self.is_question_terminator(ch)) and not is_inner_dot:
                seg = "".join(buf).strip()
                if seg:
                    sents.append((seg, self.is_question_terminator(ch) or self.ends_with_question(seg)))
                buf = []
            else:
                buf.append(ch)
        tail = "".join(buf).strip()
        if tail:
            sents.append((tail, self.ends_with_question(tail)))
        res: list[tuple[str, bool]] = []
        for seg, iq in sents:
            subs = _split_clauses_raw(seg, sep_set)
            for i_sub, sub in enumerate(subs):
                if _strip_punct(sub):
                    res.append((sub, iq if i_sub == len(subs) - 1 else False))
        return res

    @staticmethod
    def _whole_or_sub_units(txt: str, tokenizer: AnySubwordTokenizer | CharVocab | None) -> list[str]:
        clean = _norm_surface(txt)
        if not clean:
            return []
        items = segment_units_with_gaps(clean, tokenizer, None)
        if not _has_latin_or_spaced_words(clean):
            return [u.lower() for u, _ in items if _is_word_unit(u)]
        out_w: list[str] = []
        force_break = False
        for u, sp in items:
            if not _is_word_unit(u):
                force_break = True
                continue
            ul = u.lower()
            if out_w and not sp and not force_break:
                out_w[-1] = out_w[-1] + ul
            else:
                out_w.append(ul)
            force_break = False
        return out_w

    @staticmethod
    def _demote_compound_topic_connectors(
        topic_connectors: list[str],
        connectors: list[str],
        rel_connectors: list[str],
    ) -> tuple[list[str], list[str]]:
        """Demote compound `rel + topic` forms (e.g. `には` = `に` + `は`) from `topic_connectors` to `rel_connectors`."""
        raw_topic_low = {c.lower() for c in topic_connectors if c}
        non_topic_low = {c.lower() for c in (connectors + rel_connectors) if c and c.lower() not in raw_topic_low}
        comp_demote = {
            c.lower()
            for c in topic_connectors
            if len(c) >= 2
            and any(
                c.lower() == rc + tc2
                for rc in non_topic_low
                for tc2 in raw_topic_low
                if rc and tc2 and tc2 != c.lower()
            )
        }
        if not comp_demote or len(comp_demote) >= len(topic_connectors):
            return topic_connectors, rel_connectors
        demoted = [c for c in topic_connectors if c.lower() in comp_demote]
        new_topic = [c for c in topic_connectors if c.lower() not in comp_demote]
        rel_seen = {r.lower() for r in rel_connectors if r}
        new_rel = list(rel_connectors) + [c for c in demoted if c.lower() not in rel_seen]
        return new_topic, new_rel

    def derive_connector_roles(
        self,
        texts: Iterable[str],
        tokenizer: AnySubwordTokenizer | CharVocab | None = None,
    ) -> tuple[list[str], list[str]]:
        """Partition `self.connectors` into clause-opening `topic_connectors` and medial `rel_connectors`."""
        cands = [c for c in self.connectors[:16] if c]
        if not cands:
            return [], []
        cs = {c.lower() for c in cands}
        one_c = [c.lower() for c in cands if len(c) == 1]
        use_subword_np = isinstance(tokenizer, MinimalSubstitutionTokenizer)
        verb_tails = {t.lower() for t in (self.copula_endings + self.inflection_suffixes) if t}
        start_c: Counter[str] = Counter()
        q_open_c: Counter[str] = Counter()
        mid_c: Counter[str] = Counter()
        np_link: Counter[str] = Counter()
        pos_sum: dict[str, float] = defaultdict(float)
        prec_wins: dict[str, Counter[str]] = defaultdict(Counter)
        q_clauses = 0

        for n_seen, ln in enumerate(texts):
            if n_seen >= 30000:
                break
            if not ln:
                continue
            for sub, is_q in self._clauses_with_q(str(ln)):
                clean = _norm_surface(sub)
                if not clean:
                    continue
                raw_u = self._whole_or_sub_units(clean, tokenizer)
                if " " not in clean and isinstance(tokenizer, MinimalSubstitutionTokenizer):
                    us: list[str] = []
                    for idx_i, u in enumerate(raw_u):
                        peeled = False
                        if idx_i < len(raw_u) - 1 and len(u) >= 3 and u not in cs:
                            for c in one_c:
                                if u.endswith(c) and len(u[:-1]) >= 2 and u[:-1] in tokenizer.stoi and u[:-1] not in verb_tails:
                                    us.extend([u[:-1], c])
                                    peeled = True
                                    break
                        if not peeled:
                            us.append(u)
                else:
                    us = raw_u
                n = len(us)
                if n >= 2:
                    start_c[us[0]] += 1
                    if is_q:
                        q_open_c[us[0]] += 1
                if is_q:
                    q_clauses += 1
                    continue
                if n < 3:
                    continue
                fp: dict[str, int] = {}
                for idx_u in range(1, n - 1):
                    u = us[idx_u]
                    if u in cs and us[idx_u - 1] not in verb_tails:
                        if u not in fp:
                            fp[u] = idx_u
                            mid_c[u] += 1
                            pos_sum[u] += idx_u / (n - 1)
                        if use_subword_np:
                            if any(us[k_np] in cs for k_np in range(idx_u + 2, min(n, idx_u + 4))):
                                np_link[u] += 1
                        elif idx_u + 2 < n and us[idx_u + 2] in cs:
                            np_link[u] += 1
                if len(fp) >= 2:
                    ord_c = sorted(fp.items(), key=lambda kv: kv[1])
                    for a_i in range(len(ord_c)):
                        for b_i in range(a_i + 1, len(ord_c)):
                            prec_wins[ord_c[a_i][0]][ord_c[b_i][0]] += 1

        adnom_thr = 0.60 if use_subword_np else 0.48
        adnominal = {
            u.lower()
            for u in cands
            if mid_c[u.lower()] >= 50 and (np_link[u.lower()] / mid_c[u.lower()]) >= adnom_thr
        }
        non_adnom = [u.lower() for u in cands if u.lower() not in adnominal]
        is_inv: dict[str, bool] = {}
        is_coord: dict[str, bool] = {}
        for c in cands:
            ul = c.lower()
            sc = start_c[ul]
            mc = mid_c[ul]
            qc = q_open_c[ul]
            inv_u = qc >= max(2, q_clauses // 400) and (qc / max(1, sc)) >= 0.55 and mc >= max(1, sc // 2)
            is_inv[ul] = inv_u
            is_coord[ul] = (not inv_u) and sc >= 10 and (sc / max(1, sc + mc)) >= 0.12

        topic_scored: list[tuple[float, str]] = []
        for idx_r, c in enumerate(cands):
            ul = c.lower()
            if ul in adnominal or is_coord[ul]:
                continue
            mc = mid_c[ul]
            mu_pos = (pos_sum[ul] / mc) if mc > 0 else 0.50
            w_cnt = sum(prec_wins[ul][o] for o in non_adnom if o != ul)
            l_cnt = sum(prec_wins[o][ul] for o in non_adnom if o != ul)
            prec_no_gen = w_cnt / max(1, w_cnt + l_cnt) if (w_cnt + l_cnt) > 0 else 0.50
            rank_bonus = 1.0 - (idx_r / max(1, len(cands)))
            if is_inv[ul] or (mc >= 5 and prec_no_gen >= 0.62 and mu_pos <= 0.38):
                sc_t = (2.0 if is_inv[ul] else 1.0) * (0.5 + prec_no_gen) * (1.2 - mu_pos) + 0.25 * rank_bonus
                topic_scored.append((sc_t, c))
        topic_scored.sort(reverse=True)
        topic_connectors = [c for _, c in topic_scored]
        if not topic_connectors:
            topic_connectors = [c for c in cands if c.lower() not in adnominal][:3] or cands[:3]
        topic_connectors, _ = self._demote_compound_topic_connectors(topic_connectors, cands, [])
        topic_low = {c.lower() for c in topic_connectors}
        one_char_inf = {s.lower() for s in self.inflection_suffixes if len(s) == 1}
        rel_connectors = [
            c for c in cands
            if c.lower() not in adnominal
            and not is_coord[c.lower()]
            and c.lower() not in topic_low
            and c.lower() not in one_char_inf
        ]
        if not rel_connectors:
            rel_connectors = [c for c in cands if c.lower() not in topic_low and c.lower() not in one_char_inf][:8] or [c for c in cands if c.lower() not in topic_low][:8]
        return topic_connectors, rel_connectors

    def compute_bound_neg_units(self, sample_lines: Iterable[str], tokenizer: Any) -> list[str]:
        """Unsupervisedly separate attached/bound negators (`ません`, `ない`) from standalone words (`aren't`, `not`)."""
        neg_set = {n.lower() for n in self.neg_units if n}
        if not neg_set:
            self.bound_neg_units = []
            return []
        attached_cnt: Counter[str] = Counter()
        free_cnt: Counter[str] = Counter()
        max_nu_len = max(len(n) for n in neg_set)
        for ln in list(sample_lines)[:8000]:
            items = [it for it in segment_units_with_gaps(_norm_surface(str(ln)), tokenizer, None) if _is_word_unit(it[0])]
            n_it = len(items)
            for i in range(n_it):
                acc = ""
                for j in range(i, n_it):
                    if j > i and items[j][1]:
                        break
                    acc += items[j][0].lower()
                    if len(acc) > max_nu_len:
                        break
                    if acc in neg_set:
                        is_word_start = (i == 0) or bool(items[i][1])
                        is_word_end = (j + 1 == n_it) or bool(items[j + 1][1])
                        if i > 0 and not items[i][1]:
                            attached_cnt[acc] += 1
                        elif is_word_start and is_word_end:
                            free_cnt[acc] += 1
        bound = [
            n for n in self.neg_units
            if n and attached_cnt[n.lower()] >= 5 and free_cnt[n.lower()] / max(1, attached_cnt[n.lower()] + free_cnt[n.lower()]) < 0.05
        ]
        self.bound_neg_units = bound
        return bound

    def discover_discourse_and_polite_neg(
        self,
        lines: Iterable[str],
        dialogues: Iterable[list[str]],
        tokenizer: AnySubwordTokenizer | CharVocab | None = None,
    ) -> None:
        """Induce optional clause-opening `discourse_openers` & alternating/polite negators without lexical rules."""
        # 1. Remove primary connectors & negators from question_endings
        qe_excl = {u.lower() for u in (self.connectors[:8] + self.topic_connectors + self.neg_units) if u}
        if qe_excl and self.question_endings:
            self.question_endings = [q for q in self.question_endings if q.lower() not in qe_excl]

        # 2. Unsupervised discourse_openers mining across clause starts
        topic_set = {t.lower() for t in self.topic_connectors if t}
        rel_set = {r.lower() for r in self.rel_connectors if r}
        excl_open = (
            topic_set
            | {d.lower() for d in self.leading_determiners if d}
            | {w.lower() for w in self.wh_units if w}
        )
        tot_occ: Counter[str] = Counter()
        start_occ: Counter[str] = Counter()
        comma_occ: Counter[str] = Counter()
        full_occ: Counter[str] = Counter()

        sample_lines: list[str] = []
        for idx_l, raw_ln in enumerate(lines):
            if idx_l >= 16000:
                break
            s_ln = str(raw_ln).strip()
            if s_ln:
                sample_lines.append(s_ln)

        sent_terms_s = self.sentence_terminators_set() or None
        cls_seps_s = self.clause_separators_set() or None
        for raw_sent_ln in sample_lines:
            for sent in _split_sentences_raw(raw_sent_ln, sent_terms_s):
                subs = [s for s in _split_clauses_raw(sent, cls_seps_s) if _strip_punct(s)]
                if not subs:
                    continue
                us_sent = self._whole_or_sub_units(sent, tokenizer)
                spaced_sent = " " in _norm_surface(sent)
                for u in set(us_sent):
                    tot_occ[u] += 1
                for i_s in range(len(us_sent) - 1):
                    tot_occ[us_sent[i_s] + (" " if spaced_sent else "") + us_sent[i_s + 1]] += 1

                for k_sub, sub_k in enumerate(subs):
                    clean_k = _norm_surface(sub_k)
                    us_k = self._whole_or_sub_units(clean_k, tokenizer)
                    if not us_k:
                        continue
                    spaced_k = _has_latin_or_spaced_words(clean_k)
                    has_next_sub = (k_sub < len(subs) - 1)
                    cands_k: list[tuple[str, int]] = [(us_k[0], 1)]
                    if len(us_k) >= 2:
                        cands_k.append((us_k[0] + (" " if spaced_k else "") + us_k[1], 2))
                    for cand, ku in cands_k:
                        if not cand or len(cand) > 10 or cand in excl_open:
                            continue
                        # Standalone comma subclause `[cand,]` (e.g. `実は、` / `Well,`)
                        if ku == len(us_k) and has_next_sub:
                            start_occ[cand] += 1
                            comma_occ[cand] += 1
                            nxt_u = self._whole_or_sub_units(subs[k_sub + 1], tokenizer)
                            if len(nxt_u) >= 3 and any(t in nxt_u[1:-1] for t in topic_set):
                                full_occ[cand] += 1
                        elif ku < len(us_k):
                            rest_u = us_k[ku:]
                            has_med_topic = len(rest_u) >= 3 and any(t in rest_u[1:-1] for t in topic_set)
                            if has_med_topic:
                                start_occ[cand] += 1
                                full_occ[cand] += 1
                            else:
                                start_occ[cand] += 1

        open_scored: list[tuple[float, str]] = []
        min_start = max(4, len(sample_lines) // 2500)
        for cand, sc in start_occ.items():
            cc = comma_occ[cand]
            fc = full_occ[cand]
            tot_c = max(1, tot_occ[cand])
            # Exclude open-ended referential phrases containing connectors (`それが` etc.)
            if any(cand.endswith(t) or cand.endswith(r) for t in topic_set for r in () ) or (
                any(cand != c_u and cand.endswith(c_u) and len(cand) >= 2 for c_u in (rel_set | topic_set)) and fc == 0
            ):
                continue
            if sc >= min_start and ((cc >= 3 and (cc / sc) >= 0.20) or (fc >= max(5, min_start) and (fc / sc) >= 0.45)) and (sc / tot_c) >= 0.20 and ((cc + fc) / sc) >= 0.35:
                open_scored.append((float(cc + fc) * (0.5 + cc / sc), cand))
        open_scored.sort(reverse=True)
        if open_scored:
            self.discourse_openers = [c for _, c in open_scored[:60]]

        # 3. Polite/alternating clause-final negators via Q->A same-stem tail inversion
        neg_set = {n.lower() for n in self.neg_units if n}
        conn_excl = topic_set | rel_set | {c.lower() for c in self.connectors if c}
        tail_set = {t.lower() for t in self.copula_endings if t}
        one_tail = {t.lower() for t in self.copula_endings if len(t) == 1}
        q_mark_tails = {q.lower() for q in self.question_endings if q} | {q.lower() for q in self.question_terminators if q}

        tot_u: Counter[str] = Counter()
        a_flip: Counter[str] = Counter()
        a_same: Counter[str] = Counter()
        stem_by_u: dict[str, Counter[str]] = defaultdict(Counter)
        same_stem_qa: Counter[tuple[str, str]] = Counter()

        def _extract_stem_tail(clause_txt: str, *, strip_q: bool = False) -> tuple[str, str] | None:
            us = self._whole_or_sub_units(clause_txt, tokenizer)
            while len(us) >= 2 and (
                us[-1] in one_tail
                or (
                    strip_q
                    and (
                        us[-1] in q_mark_tails
                        or (len(us[-1]) == 1 and unicodedata.category(us[-1]).startswith("P"))
                    )
                )
            ):
                us.pop()
            if len(us) >= 2:
                st_u, tl_u = us[-2], us[-1]
                if 2 <= len(tl_u) <= 5 and tl_u not in conn_excl and 1 <= len(st_u) <= 4 and st_u not in conn_excl:
                    return st_u, tl_u
            return None

        non_q_clauses_for_modals: list[str] = []
        for sent in sample_lines:
            for sub, iq in self._clauses_with_q(sent):
                if iq:
                    continue
                non_q_clauses_for_modals.append(sub)
                pair_st = _extract_stem_tail(sub)
                if pair_st is not None:
                    st_u, tl_u = pair_st
                    if not any(nu in tl_u for nu in neg_set):
                        tot_u[tl_u] += 1
                        stem_by_u[tl_u][st_u] += 1

        open_sent_cnt: Counter[str] = Counter()
        later_sent_cnt: Counter[str] = Counter()
        for idx_d, turns in enumerate(dialogues):
            if idx_d >= 8000:
                break
            t_list = [str(t) for t in turns if t]
            for idx_t, cur in enumerate(t_list):
                sents_d = _split_sentences_raw(cur, sent_terms_s)
                if (
                    sents_d
                    and not self.ends_with_question(sents_d[0])
                    and not any(_is_clause_separator(ch, cls_seps_s) for ch in sents_d[0])
                ):
                    cl0 = _norm_surface(sents_d[0]).lower()
                    us0 = [u for u, _ in segment_units_with_gaps(cl0, tokenizer) if _is_word_unit(u)]
                    if 1 <= len(us0) <= 2 and cl0 and all(_is_word_unit(ch) for ch in cl0.replace(" ", "")):
                        if idx_t <= 1:
                            open_sent_cnt[cl0] += 1
                        else:
                            later_sent_cnt[cl0] += 1
                for sub, iq in self._clauses_with_q(cur):
                    if iq:
                        continue
                    non_q_clauses_for_modals.append(sub)
                    pair_st = _extract_stem_tail(sub)
                    if pair_st is not None:
                        st_u, tl_u = pair_st
                        if not any(nu in tl_u for nu in neg_set):
                            tot_u[tl_u] += 1
                            stem_by_u[tl_u][st_u] += 1
            for i_t in range(len(t_list) - 1):
                q_t, a_t = t_list[i_t], t_list[i_t + 1]
                if not (self.ends_with_question(q_t) or any(self.is_question_terminator(ch) for ch in q_t)):
                    continue
                q_low = q_t.lower()
                q_st_pairs: list[tuple[str, str]] = []
                for sub_q, _ in self._clauses_with_q(q_t):
                    pq = _extract_stem_tail(sub_q, strip_q=True)
                    if pq is not None:
                        q_st_pairs.append(pq)
                for sub_a, iqa in self._clauses_with_q(a_t):
                    if iqa:
                        continue
                    pa = _extract_stem_tail(sub_a)
                    if pa is None:
                        continue
                    st_a, tl_a = pa
                    if not any(nu in tl_a for nu in neg_set):
                        if tl_a in q_low:
                            a_same[tl_a] += 1
                        else:
                            a_flip[tl_a] += 1
                        for st_q, tl_q in q_st_pairs:
                            if st_q == st_a and tl_q != tl_a:
                                same_stem_qa[(tl_q, tl_a)] += 1

        aff_tails = {
            t.lower()
            for t in self.copula_endings
            if 2 <= len(t) <= 4
            and tot_u[t.lower()] >= 30
            and (a_flip[t.lower()] / max(1, a_flip[t.lower()] + a_same[t.lower()])) <= 0.55
        }
        new_negs: set[str] = set()
        strip_from_copula: set[str] = set()
        confirmed_alt_pairs: list[tuple[str, str]] = []
        for (t_pos, t_cand), s_qa in same_stem_qa.most_common(40):
            if s_qa < 12 or t_pos not in aff_tails or any(nu in t_cand for nu in neg_set):
                continue
            af, as_ = a_flip[t_cand], a_same[t_cand]
            if af < 15 or (af / max(1, af + as_)) < 0.78:
                continue
            shared_st = [
                (min(stem_by_u[t_pos][s], stem_by_u[t_cand][s]), s)
                for s in stem_by_u[t_cand]
                if stem_by_u[t_pos][s] >= 2 and stem_by_u[t_cand][s] >= 2 and 1 <= len(s) <= 4 and len(s + t_cand) <= 6
            ]
            if len(shared_st) >= 3:
                shared_st.sort(reverse=True)
                strip_from_copula.add(t_cand)
                confirmed_alt_pairs.append((t_pos, t_cand))
                if t_cand not in conn_excl:
                    # Keep the productive negative tail itself (e.g. `ません`) so any unseen verb stem negates cleanly
                    new_negs.add(t_cand)
                for _, s in shared_st[:10]:
                    if (s + t_cand) not in conn_excl:
                        new_negs.add(s + t_cand)

        if confirmed_alt_pairs:
            # Discover 1-char inflectional linker syllables preceding both `t_pos` and `t_cand` on shared verb roots
            inf_seen_low = {s.lower() for s in self.inflection_suffixes if s}
            alt_text_norms = [_norm_surface(ln).lower() for ln in sample_lines[:8000]]
            for t_pos, t_cand in confirmed_alt_pairs:
                pos_root_chars: dict[str, set[str]] = defaultdict(set)
                neg_root_chars: dict[str, set[str]] = defaultdict(set)
                for st in alt_text_norms:
                    # NOTE(interim Stage 2A): whitespace-delimiter check; to be replaced in Stage 2B by learned contextual extraction.
                    if " " in st:
                        continue
                    for tail_t, bucket in ((t_pos, pos_root_chars), (t_cand, neg_root_chars)):
                        idx_t = st.find(tail_t)
                        while idx_t >= 2:
                            ch_mid = st[idx_t - 1]
                            root_pre = st[max(0, idx_t - 3) : idx_t - 1]
                            if (
                                _is_word_unit(ch_mid)
                                and ch_mid not in conn_excl
                                and len(root_pre) >= 1
                                and all(_is_word_unit(c) for c in root_pre)
                            ):
                                bucket[ch_mid].add(root_pre[-1])
                            idx_t = st.find(tail_t, idx_t + len(tail_t))
                for ch_mid, neg_roots in neg_root_chars.items():
                    shared_roots = neg_roots & pos_root_chars.get(ch_mid, set())
                    if len(shared_roots) >= 3 and ch_mid not in inf_seen_low:
                        self.inflection_suffixes.append(ch_mid)
                        inf_seen_low.add(ch_mid)

        if new_negs or strip_from_copula:
            short_alt = {t_c for t_c in strip_from_copula if len(t_c) <= 4 and t_c not in conn_excl}
            base_short = sorted(({n.lower() for n in self.neg_units if n and len(n) <= 4} | short_alt), key=len)
            extra_long = sorted(
                ({n.lower() for n in self.neg_units if n and len(n) > 4} | new_negs) - set(base_short),
                key=len,
                reverse=True,
            )
            merged_list = sorted(
                set(base_short) | set(extra_long[: max(0, 40 - len(base_short))]),
                key=lambda s: (-len(s), s),
            )
            self.neg_units = merged_list
            excl_cop = set(merged_list) | strip_from_copula
            self.copula_endings = [c for c in self.copula_endings if c.lower() not in excl_cop]

        # Discover fossilized modal-negation compounds (epistemic modifiers) and standalone polite formulas
        neg_tails = {n.lower() for n in self.neg_units if n} | strip_from_copula
        conn_set = {c.lower() for c in (self.connectors + self.topic_connectors + self.rel_connectors) if c}
        one_tail_set = {t.lower() for t in self.copula_endings if 1 <= len(t) <= 2}
        pre_neg: Counter[str] = Counter()
        pre_other: Counter[str] = Counter()
        left_content: dict[str, Counter[str]] = defaultdict(Counter)
        has_pred_before: Counter[str] = Counter()
        neg_pair_cnt: Counter[tuple[str, str]] = Counter()
        tail_tot_c: Counter[str] = Counter()
        tail_end_c: Counter[str] = Counter()
        n_multi_cl = 0
        for sub in non_q_clauses_for_modals:
            us_w = self._whole_or_sub_units(sub, tokenizer)
            while len(us_w) >= 2 and us_w[-1] in one_tail_set:
                us_w.pop()
            if len(us_w) >= 2:
                n_multi_cl += 1
                for i_w, uw in enumerate(us_w):
                    tail_tot_c[uw] += 1
                    if i_w == len(us_w) - 1:
                        tail_end_c[uw] += 1
            us = [u.lower() for u, _ in segment_units_with_gaps(_norm_surface(sub), tokenizer) if _is_word_unit(u)]
            while len(us) >= 2 and us[-1] in one_tail_set:
                us.pop()
            for idx_u, u_cur in enumerate(us):
                if len(u_cur) < 2 or u_cur in conn_set or u_cur in neg_tails:
                    continue
                if idx_u + 1 == len(us) - 1 and us[idx_u + 1] in neg_tails:
                    nt = us[idx_u + 1]
                    pre_neg[u_cur] += 1
                    neg_pair_cnt[(u_cur, nt)] += 1
                    if idx_u >= 1:
                        has_pred_before[u_cur] += 1
                        if us[idx_u - 1] not in conn_set:
                            left_content[u_cur][us[idx_u - 1]] += 1
                else:
                    pre_other[u_cur] += 1

        modal_compounds: list[str] = []
        formula_compounds: list[str] = []
        for u_cur, c_neg in pre_neg.most_common(40):
            bound_ratio = c_neg / max(1, c_neg + pre_other[u_cur])
            pred_ratio = has_pred_before[u_cur] / max(1, c_neg)
            if c_neg >= 8 and bound_ratio >= 0.78 and len(left_content[u_cur]) >= 6 and pred_ratio >= 0.75:
                for nt in neg_tails:
                    if neg_pair_cnt[(u_cur, nt)] >= 3:
                        comp = f"{u_cur} {nt}" if _has_latin_or_spaced_words(u_cur + nt) else (u_cur + nt)
                        modal_compounds.append(comp)
            elif c_neg >= 15 and bound_ratio >= 0.85 and pred_ratio <= 0.20:
                for nt in neg_tails:
                    if neg_pair_cnt[(u_cur, nt)] >= 10:
                        comp = f"{u_cur} {nt}" if _has_latin_or_spaced_words(u_cur + nt) else (u_cur + nt)
                        formula_compounds.append(comp)

        if modal_compounds or formula_compounds:
            drop_neg = set(modal_compounds) | set(formula_compounds)
            self.neg_units = [n for n in self.neg_units if n.lower() not in drop_neg]
            cop_seen = {c.lower() for c in self.copula_endings}
            new_cop = [c for c in sorted(set(modal_compounds), key=len, reverse=True) if c.lower() not in cop_seen]
            if new_cop:
                self.copula_endings = new_cop + self.copula_endings
            soc_seen = {s.lower() for s in self.social_prototypes}
            for fc in sorted(set(formula_compounds), key=len, reverse=True):
                if fc.lower() not in soc_seen:
                    self.social_prototypes.append(fc)
                    soc_seen.add(fc.lower())

        tail_excl = (
            conn_set
            | neg_tails
            | {w.lower() for w in self.wh_units if w}
            | {d.lower() for d in self.discourse_openers if d}
        )
        dense_copulas = [
            uw
            for uw, ec in tail_end_c.most_common(25)
            if 2 <= len(uw) <= 4
            and ec >= max(25, n_multi_cl // 40)
            and (ec / max(1, tail_tot_c[uw])) >= 0.65
            and uw not in tail_excl
        ]
        if dense_copulas:
            cop_seen_d = {c.lower() for c in self.copula_endings}
            add_cop = [c for c in dense_copulas if c.lower() not in cop_seen_d]
            if add_cop:
                self.copula_endings = add_cop + self.copula_endings

        greet_protos = [
            cl0
            for cl0, oc in open_sent_cnt.most_common(20)
            if oc >= 10 and oc >= 2 * later_sent_cnt[cl0] and cl0 not in (conn_set | neg_tails)
        ]
        if greet_protos:
            soc_seen_g = {s.lower() for s in self.social_prototypes}
            add_greet = [g for g in greet_protos if g.lower() not in soc_seen_g]
            if add_greet:
                self.social_prototypes = add_greet + self.social_prototypes

        # Induce bound sentence-final question markers (`space_before == False` right before `?`/`？`)
        q_bound_cnt: Counter[str] = Counter()
        nq_bound_cnt: Counter[str] = Counter()
        cop_q_cnt: Counter[str] = Counter()
        cop_low_set = {c.lower() for c in self.copula_endings if c}
        active_conn_set = {c.lower() for c in (self.connectors[:12] + self.topic_connectors + self.rel_connectors) if c}
        inf_low_set = {i.lower() for i in self.inflection_suffixes if i}
        wh_excl_q = {w.lower() for w in self.wh_units if w} | neg_tails | active_conn_set | inf_low_set
        n_q_sents = 0
        n_tot_sents = 0
        for raw_ln in sample_lines:
            for sub_s in _split_sentences_keep_punct(str(raw_ln), sent_terms_s):
                is_q_s = self.ends_with_question(sub_s)
                n_tot_sents += 1
                if is_q_s:
                    n_q_sents += 1
                its_q = [it for it in segment_units_with_gaps(_norm_surface(sub_s), tokenizer, None) if _is_word_unit(it[0])]
                if len(its_q) >= 2 and not its_q[-1][1]:
                    u_last = its_q[-1][0].lower()
                    if 1 <= len(u_last) <= 5 and not u_last.isascii():
                        if is_q_s:
                            q_bound_cnt[u_last] += 1
                            if its_q[-2][0].lower() in cop_low_set:
                                cop_q_cnt[u_last] += 1
                        else:
                            nq_bound_cnt[u_last] += 1
        base_q = n_q_sents / max(1, n_tot_sents)
        cop_post_thr = max(0.25, min(0.50, 2.5 * base_q))
        kept_q_end = [q for q in self.question_endings if q and not q.isascii()]
        q_seen = {q.lower() for q in kept_q_end}
        for u_q, qc in q_bound_cnt.most_common(30):
            nqc = nq_bound_cnt[u_q]
            post_q = qc / max(1, qc + nqc)
            is_cop_clitic = cop_q_cnt[u_q] >= 12 and (cop_q_cnt[u_q] / max(1, qc)) >= 0.70 and post_q >= cop_post_thr
            if qc >= 8 and (post_q >= 0.78 or is_cop_clitic) and u_q not in wh_excl_q and u_q not in q_seen:
                kept_q_end.append(u_q)
                q_seen.add(u_q)
        self.question_endings = kept_q_end
        if q_seen:
            self.copula_endings = [c for c in self.copula_endings if c.lower() not in q_seen]

        self.discover_clause_links_and_anaphora(sample_lines, tokenizer=tokenizer)
        self.compute_bound_neg_units(sample_lines, tokenizer=tokenizer)

    def discover_clause_links_and_anaphora(
        self,
        lines: Iterable[str],
        tokenizer: AnySubwordTokenizer | CharVocab | None = None,
        *,
        prose_lines: Iterable[str] | None = None,
        chat_lines: Iterable[str] | None = None,
    ) -> None:
        """Induce comma-boundary linkers (`clause_conjunctions`, `clause_final_linkers`) & `anaphoric_pronouns` without lexical rules."""
        topic_set = {t.lower() for t in self.topic_connectors if t}
        neg_set = {n.lower() for n in self.neg_units if n}
        wh_set = {w.lower() for w in self.wh_units if w}
        det_set = {d.lower() for d in self.leading_determiners if d}
        excl_conj = topic_set | neg_set | wh_set | det_set

        tot_tok: Counter[str] = Counter()
        post_comma: Counter[str] = Counter()
        pre_comma: Counter[str] = Counter()
        subj_init: Counter[str] = Counter()
        subj_cont: Counter[str] = Counter()
        q_inv_subj: Counter[str] = Counter()
        subj_preds: dict[str, set[str]] = defaultdict(set)
        n_lines_seen = 0

        sent_terms_a = self.sentence_terminators_set() or None
        cls_seps_a = self.clause_separators_set() or None
        for idx_l, raw_ln in enumerate(lines):
            if idx_l >= 24000:
                break
            raw_s = str(raw_ln).strip()
            if not raw_s:
                continue
            n_lines_seen += 1
            sents = [s for s in _split_sentences_raw(raw_s, sent_terms_a) if _strip_punct(s)]
            is_q_line = self.ends_with_question(raw_s)
            for s_idx, sent in enumerate(sents):
                subs = [s for s in _split_clauses_raw(sent, cls_seps_a) if _strip_punct(s)]
                for k_sub, sub in enumerate(subs):
                    clean_s = _norm_surface(sub)
                    spaced_s = _has_latin_or_spaced_words(clean_s)
                    raw_us = self._whole_or_sub_units(clean_s, tokenizer)
                    if not raw_us:
                        continue
                    if spaced_s:
                        us: list[str] = []
                        for ru in raw_us:
                            split_ru: tuple[str, str] | None = None
                            if ru not in topic_set and ru not in neg_set and len(ru) >= 4:
                                for tc in topic_set:
                                    if ru.startswith(tc) and ru[len(tc):] in neg_set:
                                        split_ru = (tc, ru[len(tc):])
                                        break
                            if split_ru is not None:
                                us.extend([split_ru[0], split_ru[1]])
                            else:
                                us.append(ru)
                    else:
                        us = raw_us
                    for u in set(us):
                        tot_tok[u] += 1
                    if not spaced_s and len(us) >= 2:
                        tot_tok[us[-2] + us[-1]] += 1
                    if k_sub >= 1 and len(us) >= 3 and us[1] not in topic_set:
                        post_comma[us[0]] += 1
                    if k_sub < len(subs) - 1:
                        pre_comma[us[-1]] += 1
                        if not spaced_s and len(us) >= 2:
                            pre_comma[us[-2] + us[-1]] += 1
                    if is_q_line and len(us) >= 3 and us[0] in topic_set:
                        q_inv_subj[us[1]] += 1

                    # Track single-word subject immediately before a topic connector
                    for ti in range(1, min(4, len(us) - 1)):
                        if us[ti] in topic_set:
                            cand_s = us[ti - 1]
                            if cand_s not in excl_conj and len(cand_s) <= 8:
                                pred_head = us[ti + 1]
                                subj_preds[cand_s].add(pred_head)
                                if s_idx == 0 and k_sub == 0 and ti == 1:
                                    subj_init[cand_s] += 1
                                else:
                                    subj_cont[cand_s] += 1
                            break

        min_conj_tot = max(10, n_lines_seen // 700)
        conj_scored: list[tuple[float, str]] = []
        for u, pc in post_comma.most_common(100):
            if (
                pc >= 4
                and tot_tok[u] >= min_conj_tot
                and u not in excl_conj
                and len(u) <= 10
                and not any(ch.isdigit() for ch in u)
            ):
                ratio = pc / max(1, tot_tok[u])
                if ratio >= 0.10:
                    conj_scored.append((ratio * math.log1p(pc), u))
        conj_scored.sort(reverse=True)
        self.clause_conjunctions = [u for _, u in conj_scored[:28]]

        fin_scored: list[tuple[float, str]] = []
        for u, prc in pre_comma.most_common(80):
            if prc >= 5 and tot_tok[u] >= min_conj_tot and u not in (topic_set | neg_set | wh_set) and 1 <= len(u) <= 5 and not u.isascii():
                ratio = prc / max(1, tot_tok[u])
                if ratio >= 0.18:
                    fin_scored.append((ratio * math.log1p(prc), u))
        fin_scored.sort(reverse=True)
        self.clause_final_linkers = [u for _, u in fin_scored[:24]]

        prose_c: Counter[str] = Counter()
        chat_c: Counter[str] = Counter()
        n_prose, n_chat = 0, 0
        if prose_lines is not None and chat_lines is not None:
            for idx_p, pl in enumerate(prose_lines):
                if idx_p >= 6000:
                    break
                pus = self._whole_or_sub_units(str(pl), tokenizer)
                n_prose += len(pus)
                prose_c.update(pus)
            for idx_c, cl in enumerate(chat_lines):
                if idx_c >= 6000:
                    break
                cus = self._whole_or_sub_units(str(cl), tokenizer)
                n_chat += len(cus)
                chat_c.update(cus)

        conj_excl_p = set(self.clause_conjunctions) | {c.lower() for c in self.connectors if c}
        pron_scored: list[tuple[float, str]] = []
        for cand_s, preds in subj_preds.items():
            c_cont = subj_cont[cand_s]
            c_init = subj_init[cand_s]
            if n_prose > 0 and n_chat > 0:
                p_rate = prose_c[cand_s] / float(n_prose)
                c_rate = chat_c[cand_s] / float(n_chat)
                # First/second-person dialogue indexicals (`I`, `you`, `we`, `私`, `僕`, `俺`) concentrate heavily in chat over encyclopedic prose
                if c_rate > 1.8 * max(p_rate, 1e-6):
                    continue
            if (
                cand_s not in conj_excl_p
                and not any(ch.isdigit() for ch in cand_s)
                and len(preds) >= 8
                and c_cont >= 6
                and (c_cont / max(1, c_init)) >= 1.5
                and q_inv_subj[cand_s] <= 0.20 * (c_cont + c_init)
            ):
                pron_scored.append(((c_cont / max(1, c_init)) * len(preds), cand_s))
        pron_scored.sort(reverse=True)
        self.anaphoric_pronouns = [u for _, u in pron_scored[:20]]

    def prune_spurious_wh_units(
        self,
        dialogues: Iterable[list[str]],
        tokenizer: AnySubwordTokenizer | CharVocab | None = None,
    ) -> None:
        """Statistically prune clause-final/polar/declarative artifacts from `self.wh_units`."""
        if not self.wh_units:
            return
        wh_cands = {w.lower() for w in self.wh_units if w}
        polar_openers = {s.lower() for s in self.social_prototypes[:30] if s}
        q_cnt: Counter[str] = Counter()
        q_end: Counter[str] = Counter()
        nq_cnt: Counter[str] = Counter()
        qa_tot: Counter[str] = Counter()
        qa_polar: Counter[str] = Counter()

        for turns in dialogues:
            if not turns:
                continue
            for idx_t, cur in enumerate(turns):
                subs = self._clauses_with_q(str(cur))
                is_q_turn = any(iq for _, iq in subs)
                us_all: list[str] = []
                for sub, iq in subs:
                    us = self._whole_or_sub_units(_norm_surface(sub), tokenizer)
                    us_all.extend(us)
                    if iq and us:
                        for idx_u, u in enumerate(us):
                            if u in wh_cands:
                                q_cnt[u] += 1
                                if idx_u == len(us) - 1:
                                    q_end[u] += 1
                    elif not iq:
                        for u in set(us):
                            if u in wh_cands:
                                nq_cnt[u] += 1
                if is_q_turn and idx_t + 1 < len(turns):
                    ans = str(turns[idx_t + 1])
                    ans_u = self._whole_or_sub_units(_norm_surface(ans), tokenizer)
                    first_cl = self._clauses_with_q(ans)
                    first_sub_u = self._whole_or_sub_units(_norm_surface(first_cl[0][0]), tokenizer) if first_cl else []
                    is_pol_ans = bool(ans_u and (ans_u[0] in polar_openers or "".join(first_sub_u) in polar_openers))
                    for u in set(us_all):
                        if u in wh_cands:
                            qa_tot[u] += 1
                            if is_pol_ans:
                                qa_polar[u] += 1

        kept_wh: list[str] = []
        end_existing = set(self.question_endings)
        conn_excl_wh = {c.lower() for c in (self.topic_connectors + self.rel_connectors) if c}
        for w in self.wh_units:
            wl = w.lower()
            if wl in conn_excl_wh:
                continue
            qc = q_cnt[wl]
            if qc > 0 and (q_end[wl] / qc) >= 0.80:
                if qc >= 20 and w not in end_existing:
                    self.question_endings.append(w)
                    end_existing.add(w)
                continue
            if qc == 0 or nq_cnt[wl] > 5 * qc:
                continue
            if qa_tot[wl] >= 10 and (qa_polar[wl] / qa_tot[wl]) >= 0.35:
                continue
            kept_wh.append(w)
        if kept_wh:
            self.wh_units = kept_wh[:22]

    @classmethod
    def fit(
        cls,
        corpus_source: Path | Iterable[dict] | Iterable[list[dict]],
        tree: GrowingUnitTree | None = None,
        tokenizer: AnySubwordTokenizer | CharVocab | None = None,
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

        stats_seed = cls()
        dlg_texts_seed = [[t.get("text", "").strip() for t in d if t.get("text")] for d in docs]
        stats_seed.discover_punctuation_roles(raw_lines[:60000], dlg_texts_seed)
        _clauses_with_q = stats_seed._clauses_with_q
        _cls_seps_fit = stats_seed.clause_separators_set() or None

        def _whole_or_sub_units(txt: str) -> list[str]:
            return cls._whole_or_sub_units(txt, tokenizer)

        sample_lines = raw_lines[:60000]
        unit_seqs: list[tuple[str, list[str], bool]] = []
        for ln in sample_lines:
            for sub, is_q in _clauses_with_q(ln):
                us = _whole_or_sub_units(sub)
                if us:
                    unit_seqs.append((sub, us, is_q))

        left_u: dict[str, Counter[str]] = defaultdict(Counter)
        right_u: dict[str, Counter[str]] = defaultdict(Counter)
        mid_cnt: Counter[str] = Counter()
        start_cnt: Counter[str] = Counter()
        end_cnt: Counter[str] = Counter()
        q_open: Counter[str] = Counter()
        nq_open: Counter[str] = Counter()
        comma_after_start: Counter[str] = Counter()
        spaced_after_start: Counter[str] = Counter()
        right_after_start: dict[str, Counter[str]] = defaultdict(Counter)
        right_after_q_start: dict[str, Counter[str]] = defaultdict(Counter)

        for ln, us, is_q in unit_seqs:
            n = len(us)
            if n >= 2:
                start_cnt[us[0]] += 1
                if is_q:
                    q_open[us[0]] += 1
                    right_after_q_start[us[0]][us[1]] += 1
                else:
                    nq_open[us[0]] += 1
                right_after_start[us[0]][us[1]] += 1
                if " " in _norm_surface(ln):
                    its_sp = segment_units_with_gaps(_norm_surface(ln), tokenizer, None)
                    w_gaps = [it for it in its_sp if _is_word_unit(it[0])]
                    if len(w_gaps) >= 2:
                        # Either multi-unit subword first word (`w` `ell`) followed by gap at word boundary, or gap right at [1]
                        if w_gaps[1][1] or (len(us[0]) > len(w_gaps[0][0]) and any(it[1] for it in w_gaps[1:])):
                            spaced_after_start[us[0]] += 1
                rest_ln = ln.lower().lstrip()
                if rest_ln.startswith(us[0]):
                    after_u0 = rest_ln[len(us[0]):].lstrip()
                    if after_u0 and _is_clause_separator(after_u0[0], _cls_seps_fit):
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

        q_n_u = sum(1 for _, _, iq in unit_seqs if iq)
        raw_aux = {
            u for u, qc in q_open.items()
            if qc >= max(2, q_n_u // 400)
            and (qc / max(1, start_cnt[u])) >= 0.45
            and mid_cnt[u] >= (max(5, start_cnt[u], len(unit_seqs) // 600) if len(unit_seqs) >= 5000 else start_cnt[u])
            and (len(unit_seqs) < 5000 or (_entropy(left_u[u]) >= 2.0 and _entropy(right_u[u]) >= 0.8))
        }
        q_open_aux = {
            u for u in raw_aux
            if (
                sum(v for k, v in right_after_q_start[u].items() if k in raw_aux)
                / max(1, sum(right_after_q_start[u].values()))
            ) < 0.25
        }

        # Early Wh-unit discovery (excludes polar auxiliary-inverted Y/N questions while preserving Wh-in-situ & Wh-fronted questions)
        wh_lines = [t.get("text", "").strip() for d in docs for t in d if t.get("text")] + raw_lines
        q_grams: Counter[str] = Counter()
        spaced_q_grams: Counter[str] = Counter()
        nq_grams: Counter[str] = Counter()
        q_end_cnt: Counter[str] = Counter()
        nq_end_cnt: Counter[str] = Counter()
        q_n, nq_n = 0, 0
        for ln in wh_lines[:80000]:
            for sub, is_q in _clauses_with_q(ln):
                q_n += int(is_q)
                nq_n += int(not is_q)
                norm_sub = _norm_surface(sub)
                is_spaced_sub = " " in norm_sub
                us_w = _whole_or_sub_units(sub)
                seen_u = set(us_w)
                if not isinstance(tokenizer, MinimalSubstitutionTokenizer) and not is_spaced_sub:
                    st_w = norm_sub.lower()
                    for k in (2, 3):
                        for i_w in range(len(st_w) - k + 1):
                            g_w = st_w[i_w:i_w + k]
                            if all(_is_word_unit(ch) for ch in g_w):
                                seen_u.add(g_w)
                if is_q:
                    if not (us_w and us_w[0] in q_open_aux):
                        for g_w in seen_u:
                            q_grams[g_w] += 1
                            if is_spaced_sub:
                                spaced_q_grams[g_w] += 1
                else:
                    for g_w in seen_u:
                        nq_grams[g_w] += 1
                if len(us_w) >= 2:
                    (q_end_cnt if is_q else nq_end_cnt)[us_w[-1]] += 1

        min_q = max(2, q_n // 500)
        q_smooth = max(1.0, 0.0001 * q_n)
        nq_smooth = max(1.0, 0.0001 * nq_n)
        early_wh_set: set[str] = set()
        for g, c in q_grams.items():
            if c < min_q or g in q_open_aux:
                continue
            rq = right_after_q_start.get(g)
            aux_follow_ratio = (sum(v for k, v in rq.items() if k in q_open_aux) / max(1, sum(rq.values()))) if rq else 0.0
            if (nq_grams[g] / max(1, nq_n)) > 0.04 and aux_follow_ratio < 0.25:
                continue
            if len(q_open_aux) >= 3 and spaced_q_grams[g] >= max(1, c // 2) and (q_open[g] / max(1, c)) < 0.30:
                continue
            p_q = (c + 1.0) / (q_n + 20.0 * q_smooth)
            p_nq = (nq_grams[g] + nq_smooth) / (nq_n + 20.0 * nq_smooth)
            if (
                ((p_q / p_nq) >= 2.5 and mid_cnt[g] <= max(2, start_cnt[g] * 3))
                or (q_open[g] >= max(2, q_n // 400) and (q_open[g] / max(1, start_cnt[g])) >= 0.55 and aux_follow_ratio >= 0.30)
            ):
                early_wh_set.add(g)

        pre_aux_cnt: Counter[str] = Counter()
        for _, us, _ in unit_seqs:
            for i_u in range(len(us) - 1):
                if us[i_u + 1] in q_open_aux:
                    pre_aux_cnt[us[i_u]] += 1

        # 0. Identify leading determiners/articles FIRST (whitespace-delimited phrase openers without pause/comma, high right diversity)
        det_scores: list[tuple[float, str]] = []
        for u, scnt in start_cnt.items():
            tot_u = scnt + mid_cnt[u] + end_cnt[u]
            if len(u) > 4 or scnt < max(2, len(unit_seqs) // 15000) or tot_u == 0 or u in early_wh_set or u in q_open_aux:
                continue
            if spaced_after_start[u] < max(2, scnt // 3):
                continue
            if (end_cnt[u] / tot_u) > 0.02 or (comma_after_start[u] / max(1, scnt)) >= 0.20:
                continue
            sr = scnt / tot_u
            hl_mid = _entropy(left_u[u]) if mid_cnt[u] > 0 else 0.0
            hr_mid = _entropy(right_u[u]) if mid_cnt[u] > 0 else 0.0
            hr_s = _entropy(right_after_start[u])
            q_rate_u = q_open[u] / max(1, scnt)
            if q_rate_u >= 0.20 or (nq_open[u] / tot_u) < 0.010:
                continue
            if len(unit_seqs) >= 5000:
                if q_open_aux and (pre_aux_cnt[u] / tot_u) >= 0.015:
                    continue
                ok_det = (
                    (mid_cnt[u] >= max(3, int(2.5 * scnt)) and hr_mid > hl_mid + 0.35 and hr_s >= 1.0)
                    or (mid_cnt[u] >= 20 * scnt and hr_mid >= hl_mid and hr_s >= 1.2)
                )
                sc_det = (hr_mid - hl_mid + 0.2) * hr_s * math.log1p(tot_u)
            else:
                ok_det = (sr >= 0.30 and hr_s >= 0.40 and hl_mid < 1.2) or (hr_mid > hl_mid + 0.25 and hr_s >= 0.8)
                sc_det = hr_s * max(sr, 0.15) * math.log1p(tot_u)
            if ok_det:
                det_scores.append((sc_det, u))
        det_scores.sort(reverse=True)
        leading_determiners = [u for _, u in det_scores[:10]]
        det_set = set(leading_determiners)

        # 1. Connectors via bilateral neighbor entropy + mid-clause concentration + SVO question inversion boost
        phi_r_map = tree.phi_right if tree is not None else {}
        phi_l_map = tree.phi_left if tree is not None else {}
        min_mid = max(2, len(unit_seqs) // 2500)
        conn_scores: list[tuple[float, str]] = []
        for u, freq in mid_cnt.items():
            if freq < min_mid or u in det_set or u in early_wh_set:
                continue
            tot_u = freq + start_cnt[u] + end_cnt[u]
            sr = start_cnt[u] / max(1, tot_u)
            er = end_cnt[u] / max(1, tot_u)
            hl = _entropy(left_u[u])
            hr = _entropy(right_u[u])
            if hl <= 0.1 or hr <= 0.1:
                continue
            q_rate_u = q_open[u] / max(1, start_cnt[u])
            is_inverting_copula = q_open[u] >= max(2, q_n // 400) and q_rate_u >= 0.60 and freq >= start_cnt[u]
            sr_factor = 1.0 if is_inverting_copula else ((1.0 - sr) ** 2)
            er_factor = ((1.0 - min(er, 0.35)) ** 2) if er < 0.25 else ((1.0 - er) ** 4)
            inv_boost = (1.0 + 4.0 * q_rate_u * math.log1p(q_open[u])) if is_inverting_copula else 1.0
            phi_b = max(0.0, phi_r_map.get(u, 0.0)) + max(0.0, phi_l_map.get(u, 0.0))
            score = min(hl, hr) * sr_factor * er_factor * (1.0 + 0.25 * phi_b) * inv_boost * math.log1p(freq)
            conn_scores.append((score, u))
        conn_scores.sort(reverse=True)
        connectors = [u for _, u in conn_scores[:15]]
        conn_exclude = set(connectors[:8])
        topic_connectors = connectors[:6]
        rel_connectors = connectors[2:12]

        # 2. Position-independent polarity-flip units (paradigm clusters + clause-internal minimal pairs)
        q_pairs = [(q, a) for q, a in pairs if stats_seed.ends_with_question(q)]
        pair_flip_in: Counter[str] = Counter()
        pair_same: Counter[str] = Counter()
        non_opener_cnt: Counter[str] = Counter()
        total_seen_cnt: Counter[str] = Counter()

        for _, us, _ in unit_seqs:
            for idx, u in enumerate(us):
                total_seen_cnt[u] += 1
                if idx > 0 or len(us) == 1:
                    non_opener_cnt[u] += 1

        for u1, u2 in pairs:
            us1 = _whole_or_sub_units(u1)
            us2 = _whole_or_sub_units(u2)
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
        for ln, _, _ in unit_seqs[:25000]:
            for sub, _ in _clauses_with_q(ln):
                cu = tuple(_whole_or_sub_units(sub))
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
            cl_scored: list[tuple[float, float, list[str], list[str]]] = []
            for cl in clusters:
                if not (2 <= len(cl) <= 20):
                    continue
                multi = [u for u in cl if len(u) >= 2 and _is_word_unit(u)]
                if not multi:
                    continue
                qa_flip, qa_same, clause_occ, clause_end_occ = 0, 0, 0, 0
                u_flip: Counter[str] = Counter()
                u_same: Counter[str] = Counter()
                for _, us, _ in unit_seqs[:25000]:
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
                                    u_same[u] += 1
                                else:
                                    qa_flip += 1
                                    u_flip[u] += 1
                if clause_occ == 0:
                    continue
                filtered_multi = [u for u in multi if u_flip[u] > u_same[u] or (u_flip[u] + u_same[u]) == 0]
                if not filtered_multi:
                    continue
                er = clause_end_occ / max(1, clause_occ)
                fr = qa_flip / max(1, qa_flip + qa_same) if (qa_flip + qa_same) > 0 else 0.5
                sc = er * (fr * fr) * math.log1p(max(1, qa_flip)) / math.log1p(len(cl))
                cl_scored.append((sc, fr, cl, filtered_multi))
            cl_scored.sort(key=lambda x: x[0], reverse=True)
            if cl_scored:
                best_cl_sc = cl_scored[0][0]
                for idx_c, (sc_c, fr_c, _, neg_multi) in enumerate(cl_scored[:1]):
                    if idx_c == 0 or (sc_c >= 0.25 * best_cl_sc and fr_c >= 0.72):
                        if not neg_base:
                            neg_base = min(neg_multi, key=len)
                        expanded_neg.update(neg_multi)
                if neg_base and tree is not None:
                    for u in set(clusters[0]) & (set(tree.phi_right) | set(tree.phi_left) | set(tree.id_to_unit)):
                        if len(neg_base) < len(u) <= 4 and _is_word_unit(u) and u.endswith(neg_base):
                            expanded_neg.add(u)

        ans_opener_cnt: Counter[str] = Counter()
        opener_follow_u: dict[str, Counter[str]] = defaultdict(Counter)
        for q, a in q_pairs:
            a_cl = _clauses_with_q(a)
            if len(a_cl) >= 2:
                op_us = _whole_or_sub_units(a_cl[0][0])
                rest_us = set(_whole_or_sub_units(a_cl[1][0])) - set(_whole_or_sub_units(q))
                if len(op_us) == 1:
                    op = op_us[0]
                    ans_opener_cnt[op] += 1
                    for ru in rest_us:
                        opener_follow_u[op][ru] += 1
        top_ops = [op for op, c in ans_opener_cnt.most_common(4) if c >= 5]
        maj_op = top_ops[0] if len(top_ops) >= 2 else None
        min_ops = top_ops[1:] if len(top_ops) >= 2 else []

        neg_candidates: list[tuple[float, str]] = []
        for u, mcnt in clause_minpair_cnt.most_common(80):
            if u in conn_exclude or u in det_set or u in early_wh_set:
                continue
            fl = pair_flip_in.get(u, 0)
            sm = pair_same.get(u, 0)
            tot_u = max(1, total_seen_cnt[u])
            mid_ratio = non_opener_cnt[u] / tot_u
            end_ratio = end_cnt[u] / tot_u
            if mid_ratio < 0.65 or end_ratio > 0.25:
                continue
            fr = fl / max(1, fl + sm) if (fl + sm) > 0 else 0.5
            if (fl + sm) >= 3 and fr < 0.60:
                continue
            if (fl + sm) == 0 and maj_op is None:
                continue
            if maj_op is not None and min_ops:
                maj_rate = opener_follow_u[maj_op][u] / max(1, ans_opener_cnt[maj_op])
                op_rates = sorted(
                    (opener_follow_u[mo][u] / max(1, ans_opener_cnt[mo]), opener_follow_u[mo][u], mo)
                    for mo in min_ops
                )
                best_rate, best_cnt, _ = op_rates[-1]
                second_rate = op_rates[-2][0] if len(op_rates) >= 2 else maj_rate
                min_req_cnt = 2 if len(unit_seqs) >= 2000 else 1
                if best_cnt < min_req_cnt or best_rate < 0.12 or best_rate < 5.0 * max(maj_rate, 0.005):
                    continue
                if len(op_rates) >= 2 and second_rate > 0 and best_rate < 2.5 * second_rate:
                    continue
                contrast_ratio = (best_rate + 0.01) / (maj_rate + 0.01)
            else:
                contrast_ratio = 1.0
            sc = mcnt * fr * contrast_ratio * math.log1p(fl + 1)
            neg_candidates.append((sc, u))
        neg_candidates.sort(reverse=True)
        top_neg_sc = neg_candidates[0][0] if neg_candidates else 0.0
        for sc, u in neg_candidates[:3]:
            if sc >= 1.5 and sc >= 0.20 * top_neg_sc and u not in expanded_neg:
                expanded_neg.add(u)
                if not neg_base:
                    neg_base = u

        # Unsupervised fused negative auxiliary/connector discovery via (prev, next) frames + Q->A polarity flip
        aux_bases = {
            x
            for x in ({u for _, u in conn_scores[:35]} | set(topic_connectors) | set(connectors) | q_open_aux)
            if len(x) >= 2 and x not in det_set and x not in early_wh_set
        }
        if aux_bases:
            q_pair_flip: Counter[str] = Counter()
            q_pair_same: Counter[str] = Counter()
            for u1, u2 in q_pairs:
                s1 = set(_whole_or_sub_units(u1))
                s2 = set(_whole_or_sub_units(u2))
                if len(s1 & s2) < 2:
                    continue
                for x in (s2 - s1):
                    q_pair_flip[x] += 1
                for x in (s1 & s2):
                    q_pair_same[x] += 1

            sub_frame_cnt: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
            for ln_f, us_f, _ in unit_seqs[:35000]:
                # NOTE(interim Stage 2A): whitespace-delimiter check; to be replaced in Stage 2B by learned contextual extraction.
                if " " in _norm_surface(ln_f) and 3 <= len(us_f) <= 12:
                    for idx_f in range(1, len(us_f) - 1):
                        sub_frame_cnt[(us_f[idx_f - 1], us_f[idx_f + 1])][us_f[idx_f]] += 1

            suf_bases: dict[str, set[str]] = defaultdict(set)
            suf_members: dict[str, Counter[str]] = defaultdict(Counter)
            for cnts_f in sub_frame_cnt.values():
                present_ax = [x for x in cnts_f if x in aux_bases]
                if not present_ax:
                    continue
                for y, cy in cnts_f.items():
                    if y in aux_bases or y in conn_exclude or y in det_set:
                        continue
                    for x in present_ax:
                        if not (len(x) + 1 <= len(y) <= len(x) + 3):
                            continue
                        c_sufs: list[str] = []
                        if y.startswith(x):
                            c_sufs.append(y[len(x):])
                        if len(x) >= 3 and y.startswith(x[:-1]) and len(y) == len(x) + 1:
                            c_sufs.append(x[-1] + y[len(x):])
                        for suf in c_sufs:
                            if 1 <= len(suf) <= 3:
                                suf_bases[suf].add(x)
                                suf_members[suf][y] += min(cy, cnts_f[x])

            for suf, bases in suf_bases.items():
                if len(bases) < 3:
                    continue
                mem_cnt = suf_members[suf]
                agg_fl = sum(q_pair_flip[m] for m, ov in mem_cnt.items() if ov >= 2)
                agg_sm = sum(q_pair_same[m] for m, ov in mem_cnt.items() if ov >= 2)
                if (agg_fl + agg_sm) < 10 or (agg_fl / max(1, agg_fl + agg_sm)) < 0.78:
                    continue
                if maj_op is not None and min_ops:
                    maj_sum = sum(opener_follow_u[maj_op][m] for m in mem_cnt) / max(1, ans_opener_cnt[maj_op])
                    best_min = max(
                        sum(opener_follow_u[mo][m] for m in mem_cnt) / max(1, ans_opener_cnt[mo])
                        for mo in min_ops
                    )
                    if best_min < 2.5 * max(maj_sum, 0.003):
                        continue
                for m, ov in mem_cnt.items():
                    if ov < 2:
                        continue
                    mq_tot = q_pair_flip[m] + q_pair_same[m]
                    if mq_tot < 3 or (q_pair_flip[m] / mq_tot) >= 0.70:
                        expanded_neg.add(m)
                inv_aux_bases = {a for a in (set(topic_connectors) | q_open_aux) if len(a) >= 2 and a not in det_set}
                for ax_b in inv_aux_bases:
                    cand_m = ax_b + suf
                    if total_seen_cnt.get(cand_m, 0) >= 5 and cand_m not in aux_bases and cand_m not in conn_exclude and cand_m not in det_set:
                        mq_tot = q_pair_flip[cand_m] + q_pair_same[cand_m]
                        if mq_tot < 3 or (q_pair_flip[cand_m] / mq_tot) >= 0.70:
                            expanded_neg.add(cand_m)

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

        # Phonotactically bound units (`(start_cnt + post_conn_cnt) / total_seen < 0.005`) never open an independent phrase;
        # require `len(post_conn_sources[u]) >= 2` (or `MinimalSubstitutionTokenizer` confirmed boundaries) so inner-word sub-char noise
        # like `にゅ` doesn't falsely elevate bound glides (`ゅ`) while real words following multiple connectors (`打`, `食`) pass cleanly.
        post_conn_cnt: Counter[str] = Counter()
        post_conn_sources: dict[str, set[str]] = defaultdict(set)
        minsub_bound = set(tokenizer.boundary_set) if isinstance(tokenizer, MinimalSubstitutionTokenizer) else set()
        for _, us, _ in unit_seqs:
            for idx_u in range(len(us) - 1):
                if us[idx_u] in conn_exclude:
                    nxt_u = us[idx_u + 1]
                    post_conn_cnt[nxt_u] += 1
                    post_conn_sources[nxt_u].add(us[idx_u])
        low_start_units = [
            u for u, tot_u in total_seen_cnt.items()
            if tot_u >= 15
            and len(u) == 1
            and not u.isdigit()
            and (
                (
                    start_cnt[u]
                    + (post_conn_cnt[u] if (start_cnt[u] > 0 or len(post_conn_sources[u]) >= 2 or bool(post_conn_sources[u] & minsub_bound)) else 0)
                )
                / tot_u
            ) < 0.005
        ]

        # 3. Inflection suffixes (from GrowingUnitTree clusters) & high-frequency clause tails
        topic_conn_set = set(topic_connectors)
        inflection_set: set[str] = set()
        for cl in clusters:
            if 2 <= len(cl) <= 20:
                for u in cl:
                    uc = _strip_punct(u)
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
        copula_endings = [u for _, u in clause_tail_scores[:32]]
        if tree is not None:
            for cl in clusters[:3]:
                for u in cl:
                    uc = _strip_punct(u)
                    if 2 <= len(uc) <= 3 and _is_word_unit(uc) and uc not in neg_units and uc not in conn_exclude:
                        if uc not in copula_endings:
                            copula_endings.append(uc)

        neg_paired_1char: set[str] = set()
        if neg_base and clusters:
            cl_all_1 = {u for cl in clusters[:4] for u in cl if len(u) == 1 and _is_word_unit(u) and u not in topic_conn_set}
            prev_cnt: Counter[str] = Counter()
            for ln, _, _ in unit_seqs[:25000]:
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
                    neg_paired_1char.add(ch_p)
                    if ch_p + neg_base not in expanded_neg:
                        expanded_neg.add(ch_p + neg_base)
            neg_units = sorted(expanded_neg, key=lambda s: (-len(s), s))

        # Discover productive 1-char terminal inflection endings that alternate with multi-char negators
        multi_negs = sorted((nu for nu in neg_units if len(nu) >= 2), key=len, reverse=True)
        if multi_negs:
            neg_stems: set[str] = set()
            # NOTE(interim Stage 2A): whitespace-delimiter check; to be replaced in Stage 2B by learned contextual extraction.
            text_norms = [_norm_surface(ln) for ln, _, _ in unit_seqs[:25000] if " " not in _norm_surface(ln)]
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
                tail_unit_chars = {c for c in copula_endings if c}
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
                            at_end = (
                                (nxt_i + 1 == n_st)
                                or _is_punct_or_space(st[nxt_i + 1])
                                or (st[nxt_i + 1] in tail_unit_chars)
                                or any(st.startswith(ce, nxt_i + 1) for ce in copula_endings if ce)
                            )
                            if at_end:
                                end_stem_sets[nxt].add(sub)
                for ch_e, sset in end_stem_sets.items():
                    if len(sset) >= 3 and len(sset) / max(1, len(neg_stems)) >= 0.12:
                        inflection_set.add(ch_e)
                        neg_paired_1char.add(ch_e)

        inflection_suffixes = sorted(inflection_set, key=lambda s: (-len(s), s))
        copula_endings = [u for u in copula_endings if u not in neg_paired_1char]

        # 4. Universal Wh-units discovery via `?`/`？` sentence enrichment
        wh_exclude = set(conn_exclude) | det_set | set(neg_units) | inflection_set | set(copula_endings) | q_open_aux
        if isinstance(tokenizer, MinimalSubstitutionTokenizer):
            wh_exclude |= tokenizer.boundary_set | tokenizer.paradigm_suffix_set

        wh_scored: list[tuple[float, str]] = []
        for g, c in q_grams.items():
            if c < min_q or g in wh_exclude:
                continue
            if (q_end_cnt.get(g, 0) / max(1, c)) >= 0.65 and start_cnt.get(g, 0) <= max(1, c // 20) and mid_cnt.get(g, 0) <= max(1, c // 10):
                continue
            if (nq_grams[g] / max(1, nq_n)) > 0.04:
                continue
            if len(q_open_aux) >= 3 and spaced_q_grams[g] >= max(1, c // 2) and (q_open[g] / max(1, c)) < 0.30:
                continue
            p_q = (c + 1.0) / (q_n + 20.0 * q_smooth)
            p_nq = (nq_grams[g] + nq_smooth) / (nq_n + 20.0 * nq_smooth)
            ratio = min(25.0, p_q / p_nq)
            if ratio >= 2.5:
                wh_scored.append((ratio * math.log1p(c), g))
        wh_scored.sort(reverse=True)
        wh_units = [g for _, g in wh_scored[:45]]

        # 5. Question endings & social prototypes
        q_end_scored: list[tuple[float, str]] = []
        for g, c in q_end_cnt.items():
            if c >= min_q and g not in neg_units and (c / max(1, q_n)) >= 0.04:
                nq_c = nq_end_cnt[g]
                post_q = c / max(1, c + nq_c)
                r = ((c + 1.0) / (max(1, q_n) + 20.0)) / ((nq_c + 1.0) / (max(1, nq_n) + 20.0))
                if r >= 2.5 and post_q >= 0.55:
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

        stats_out = cls(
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
            question_terminators=stats_seed.question_terminators,
            sentence_terminators=stats_seed.sentence_terminators,
            clause_separators=stats_seed.clause_separators,
        )
        stats_out.topic_connectors, stats_out.rel_connectors = stats_out.derive_connector_roles(
            sample_lines[:30000], tokenizer=tokenizer
        )
        dlg_texts = [[t.get("text", "").strip() for t in d if t.get("text")] for d in docs]
        stats_out.discover_discourse_and_polite_neg(sample_lines[:16000], dlg_texts, tokenizer=tokenizer)
        stats_out.compute_bound_neg_units(sample_lines[:16000], tokenizer=tokenizer)
        return stats_out

    def to_dict(self) -> dict:
        return {
            "connectors": self.connectors,
            "topic_connectors": self.topic_connectors,
            "rel_connectors": self.rel_connectors,
            "neg_units": self.neg_units,
            "bound_neg_units": self.bound_neg_units,
            "neg_base": self.neg_base,
            "inflection_suffixes": self.inflection_suffixes,
            "copula_endings": self.copula_endings,
            "wh_units": self.wh_units,
            "question_endings": self.question_endings,
            "social_prototypes": self.social_prototypes,
            "leading_determiners": self.leading_determiners,
            "low_start_units": self.low_start_units,
            "discourse_openers": self.discourse_openers,
            "clause_conjunctions": self.clause_conjunctions,
            "clause_final_linkers": self.clause_final_linkers,
            "anaphoric_pronouns": self.anaphoric_pronouns,
            "question_terminators": self.question_terminators,
            "sentence_terminators": self.sentence_terminators,
            "clause_separators": self.clause_separators,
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

    @classmethod
    def merge(cls, stats_list: Iterable[UnsupervisedLanguageStats]) -> UnsupervisedLanguageStats:
        """Round-robin deduplicating merge across multiple language stats objects."""
        items = list(stats_list)
        if not items:
            return cls()
        caps = {
            "connectors": 36,
            "topic_connectors": 16,
            "rel_connectors": 24,
            "neg_units": 48,
            "bound_neg_units": 48,
            "inflection_suffixes": 80,
            "copula_endings": 64,
            "wh_units": 48,
            "question_endings": 16,
            "social_prototypes": 160,
            "leading_determiners": 12,
            "low_start_units": 40,
            "discourse_openers": 80,
            "clause_conjunctions": 24,
            "clause_final_linkers": 24,
            "anaphoric_pronouns": 20,
            "question_terminators": 16,
            "sentence_terminators": 24,
            "clause_separators": 24,
        }
        merged: dict[str, list[str]] = {}
        for field_name, cap in caps.items():
            seqs = [list(getattr(s, field_name, [])) for s in items]
            out: list[str] = []
            seen: set[str] = set()
            max_len = max((len(sq) for sq in seqs), default=0)
            for idx in range(max_len):
                for sq in seqs:
                    if idx < len(sq):
                        val = sq[idx]
                        if val not in seen:
                            seen.add(val)
                            out.append(val)
                            if len(out) >= cap:
                                break
                if len(out) >= cap:
                    break
            merged[field_name] = out
        merged["topic_connectors"], merged["rel_connectors"] = cls._demote_compound_topic_connectors(
            merged["topic_connectors"], merged["connectors"], merged["rel_connectors"]
        )
        neg_base = next((s.neg_base for s in items if s.neg_base), "")
        return cls(neg_base=neg_base, **merged)


class WorkspaceExtractor:
    """Language-general utterance -> Proposition(speech_act, entity_id, element_id, polarity) mapper."""

    def __init__(
        self,
        stats: UnsupervisedLanguageStats,
        tree: GrowingUnitTree | None = None,
        registry: ConceptRegistry | None = None,
        tokenizer: AnySubwordTokenizer | CharVocab | None = None,
    ) -> None:
        self.stats = stats
        self.tree = tree
        self.registry = registry or ConceptRegistry()
        self.tokenizer = tokenizer
        self._utterance_seq = 0

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        parts = [p for p in _split_sentences_raw(text) if _strip_punct(p)]
        return parts or ([text.strip()] if text.strip() else [])

    split_clauses = staticmethod(_split_clauses_raw)
    split_sentences_keep_punct = staticmethod(_split_sentences_keep_punct)

    def _is_discourse_opener_clause(self, txt: str) -> bool:
        if not self.stats.discourse_openers:
            return False
        return _canon_key(txt) in {d.lower() for d in self.stats.discourse_openers if d}

    def _split_clauses_with_punct_info(self, text: str) -> list[tuple[str, bool, bool]]:
        """Split text into `(clause_text, is_question, has_explicit_non_q_punct)` preserving terminators and comma-topics."""
        term_set = self.stats.sentence_terminators_set() or None
        sep_set = self.stats.clause_separators_set() or None
        sent_out: list[tuple[str, bool, bool]] = []
        buf: list[str] = []
        n = len(text)
        for idx_ch, ch in enumerate(text):
            is_inner_dot = (ch == "." and idx_ch + 1 < n and not _is_punct_or_space(text[idx_ch + 1]))
            if (_is_sentence_terminator(ch, term_set) or self.stats.is_question_terminator(ch)) and not is_inner_dot:
                seg = "".join(buf).strip()
                if seg:
                    sent_out.append((seg, self.stats.is_question_terminator(ch) or self.stats.ends_with_question(seg), True))
                buf = []
            else:
                buf.append(ch)
        tail = "".join(buf).strip()
        if tail:
            sent_out.append((tail, self.stats.ends_with_question(tail), False))

        out: list[tuple[str, bool, bool, int]] = []
        for s_idx, (seg, is_q_sent, sent_had_term) in enumerate(sent_out):
            sub_entries: list[tuple[str, bool]] = []
            s_buf: list[str] = []
            for ch in seg:
                if _is_clause_separator(ch, sep_set):
                    s_cur = "".join(s_buf).strip()
                    if s_cur and _strip_punct(s_cur):
                        sub_entries.append((s_cur, True))
                    s_buf = []
                else:
                    s_buf.append(ch)
            s_tail = "".join(s_buf).strip()
            if s_tail and _strip_punct(s_tail):
                sub_entries.append((s_tail, False))
            if not sub_entries:
                continue

            # Forward-merge comma-terminated `[NP + topic_connector,]` fragments (e.g. `そういう作品は、...`)
            topic_set_m = {t.lower() for t in self.stats.topic_connectors if t}
            social_set_m = {s.lower() for s in self.stats.social_prototypes if s}
            m_idx = 0
            while m_idx < len(sub_entries) - 1:
                cur_s, cur_comma = sub_entries[m_idx]
                cur_clean = _norm_surface(cur_s)
                if cur_comma and cur_clean and not self.stats.ends_with_question(cur_s) and not self._is_discourse_opener_clause(cur_s) and _canon_key(cur_clean) not in social_set_m and self._detect_wh(cur_clean) is None:
                    ends_topic = False
                    if _has_latin_or_spaced_words(cur_clean):
                        b_words: list[str] = []
                        for bu, bsp in segment_units_with_gaps(cur_clean, self.tokenizer, self.tree):
                            if b_words and not bsp and _is_word_unit(bu) and _is_word_unit(b_words[-1]):
                                b_words[-1] = b_words[-1] + bu
                            else:
                                b_words.append(bu)
                        ends_topic = (
                            2 <= len(b_words) <= 3
                            and b_words[-1].lower() in topic_set_m
                            and not any(w.lower() in topic_set_m for w in b_words[:-1])
                        )
                    else:
                        c_items = segment_units_with_gaps(cur_clean, self.tokenizer, self.tree)
                        cur_low = cur_clean.lower()
                        ends_topic = (
                            (len(c_items) >= 2 and c_items[-1][0].lower() in topic_set_m)
                            or any(cur_low.endswith(tc) and len(cur_low) - len(tc) >= 2 for tc in topic_set_m)
                        )
                    if ends_topic:
                        nxt_s, nxt_comma = sub_entries[m_idx + 1]
                        joiner = " " if (_has_latin_or_spaced_words(cur_s) or _has_latin_or_spaced_words(nxt_s)) else ""
                        sub_entries[m_idx] = (f"{cur_s}{joiner}{nxt_s}".strip(), nxt_comma)
                        del sub_entries[m_idx + 1]
                        continue
                m_idx += 1

            # Structural comma-introducer rule
            while len(sub_entries) >= 2:
                sp0 = self._find_best_connector_units(sub_entries[0][0])
                sp1 = self._find_best_connector_units(sub_entries[1][0])
                is_disc0 = self._is_discourse_opener_clause(sub_entries[0][0])
                if (sp0 is None or is_disc0) and sp1 is not None and sp1[0] >= 1:
                    sub_entries.pop(0)
                else:
                    break
            for idx, (sub, ended_at_comma) in enumerate(sub_entries):
                sub_is_q = is_q_sent if idx == len(sub_entries) - 1 else False
                expl_non_q = (not sub_is_q) and (ended_at_comma or (idx == len(sub_entries) - 1 and sent_had_term))
                out.append((sub, sub_is_q, expl_non_q, s_idx))
        return out

    def _split_clauses_with_punct(self, text: str) -> list[tuple[str, bool]]:
        return [(s, iq) for s, iq, _, _ in self._split_clauses_with_punct_info(text)]

    def _strip_leading_determiners(self, items: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
        det_set = {d.lower() for d in self.stats.leading_determiners if d}
        out = list(items)
        if _has_latin_or_spaced_words(_join_gap_units(out)):
            while len(out) >= 2:
                w_end = 1
                while w_end < len(out) and not out[w_end][1]:
                    w_end += 1
                if w_end >= len(out):
                    break
                first_word = "".join(u.lower() for u, _ in out[:w_end])
                if first_word in det_set:
                    out = out[w_end:]
                else:
                    break
        else:
            while len(out) >= 2 and out[0][0].lower() in det_set:
                out.pop(0)
        if out:
            out[0] = (out[0][0], False)
        return out

    def _filtered_wh_units(self) -> list[str]:
        """Return statistically valid interrogative pro-forms, excluding topic-clitic or converb-inflected verbs."""
        cache_key = (
            tuple(self.stats.wh_units[:36]),
            tuple(self.stats.topic_connectors),
            tuple(self.stats.rel_connectors),
            tuple(self.stats.neg_units),
            tuple(self.stats.inflection_suffixes),
        )
        cached = getattr(self, "_filtered_wh_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        raw = [w.lower() for w in self.stats.wh_units[:36] if w]
        if not raw:
            self._filtered_wh_cache = (cache_key, [])
            return []
        raw_set = set(raw)
        t_conns = {t.lower() for t in self.stats.topic_connectors if t}
        r_conns = {r.lower() for r in self.stats.rel_connectors if r}
        negs = {n.lower() for n in self.stats.neg_units if n}
        multi_inf = {i.lower() for i in self.stats.inflection_suffixes if len(i) >= 2}
        one_inf = {i for i in self.stats.inflection_suffixes if len(i) == 1}
        out: list[str] = []
        for w in raw:
            if w in negs or any(len(n) >= 3 and n in w for n in negs):
                continue
            if any(len(tc) >= 1 and len(w) > len(tc) and not w.isascii() and (w.startswith(tc) or w.endswith(tc)) for tc in t_conns):
                continue
            has_shorter_wh_prefix = any(2 <= len(bw) < len(w) and w.startswith(bw) for bw in raw_set)
            if not w.isascii() and not has_shorter_wh_prefix:
                if any(len(inf) >= 2 and len(w) > len(inf) and w.endswith(inf) for inf in multi_inf):
                    continue
                if any(len(rc) >= 1 and len(w) > len(rc) + 1 and w.startswith(rc) for rc in r_conns) and w[-1] in one_inf:
                    continue
            out.append(w)
        self._filtered_wh_cache = (cache_key, out)
        return out

    def _unwrap_quotative_epistemic_rhs(
        self,
        rhs_items: list[tuple[str, bool]],
        rhs_raw: str,
        *,
        is_q: bool,
        spaced: bool,
        ent_in_ltm: bool = False,
    ) -> tuple[str, bool]:
        """Unwrap right-hand quotative/evidential question shells (`P って知ってましたか？` / `P っていう説もありますよね？`) without lexical hardcoding."""
        if not is_q or spaced or len(rhs_items) < 3:
            return rhs_raw, False
        rel_set = {r.lower() for r in self.stats.rel_connectors if r}
        quot_multi = {r.lower() for r in self.stats.rel_connectors if len(r) >= 2}
        # First pass (left-to-right): multi-char quotative connector (`って`) introducing a matrix or evidential tail
        for q_i in range(1, len(rhs_items) - 1):
            qu = rhs_items[q_i][0].lower()
            q_match = qu if qu in quot_multi else next((rc for rc in quot_multi if qu.startswith(rc)), None)
            if q_match is None:
                continue
            emb_r = list(rhs_items[:q_i])
            mat_r = list(rhs_items[q_i + 1:])
            if qu != q_match and len(qu) > len(q_match):
                mat_r = [(rhs_items[q_i][0][len(q_match):], False)] + mat_r
            emb_str = _join_gap_units(emb_r)
            mat_str = _join_gap_units(mat_r)
            emb_toks = self._content_tokens_for_registry(emb_str)
            mat_toks = self._content_tokens_for_registry(mat_str)
            if not emb_toks:
                continue
            mat_has_rel = any(mu.lower() in rel_set for mu, _ in mat_r)
            if len(emb_toks) >= 2 and len(mat_toks) <= 1 and not mat_has_rel:
                return emb_str, (not ent_in_ltm)
            if len(mat_toks) <= 3 and mat_has_rel:
                return emb_str, False
        return rhs_raw, False

    def _runtime_tables(self) -> dict[str, Any]:
        """Cache pure derived lookup tables from `self.stats` (keyed so tests mutating `stats` stay exact)."""
        st = self.stats
        key = (
            id(st),
            tuple(st.connectors),
            tuple(st.topic_connectors),
            tuple(st.rel_connectors),
            tuple(st.neg_units),
            tuple(st.bound_neg_units),
            tuple(st.inflection_suffixes),
            tuple(st.copula_endings),
            tuple(st.clause_final_linkers),
            tuple(st.question_endings),
            tuple(st.wh_units[:36]),
            tuple(st.leading_determiners),
            tuple(st.discourse_openers),
        )
        cached = getattr(self, "_runtime_tables_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        neg_low = frozenset(n.lower() for n in st.neg_units if n)
        wh_low = frozenset(self._filtered_wh_units())
        strip_tails = tuple(sorted(
            {
                t.lower()
                for t in (st.copula_endings + st.clause_final_linkers)
                if t and t.lower() not in neg_low and t.lower() not in wh_low
            },
            key=len,
            reverse=True,
        ))
        strip_tail_set = frozenset(strip_tails)
        bound_q_set = frozenset(
            q.lower()
            for q in st.question_endings
            if q and not q.isascii() and q.lower() not in neg_low and q.lower() not in wh_low
        )
        multi_neg_low = frozenset(n for n in neg_low if len(n) >= 2)

        func_base = {
            u.lower()
            for u in (
                st.connectors
                + st.topic_connectors
                + st.rel_connectors
                + st.leading_determiners
                + st.copula_endings
                + st.inflection_suffixes
                + st.neg_units
                + st.wh_units
                + st.discourse_openers
            )
            if u
        }
        one_char_conns = tuple(c.lower() for c in st.connectors[:12] if len(c) == 1)
        one_char_funcs = {
            u.lower()
            for u in (st.connectors + st.topic_connectors + st.rel_connectors + st.copula_endings)
            if len(u) == 1 and not u.isascii()
        }
        func_base.update(f1 + f2 for f1 in one_char_funcs for f2 in one_char_funcs)
        reg_func_set = frozenset(func_base)
        reg_tails = tuple(sorted(
            {t.lower() for t in (st.copula_endings + st.inflection_suffixes + st.neg_units) if t},
            key=len,
            reverse=True,
        ))
        reg_inf_sorted = tuple(sorted(
            {s.lower() for s in st.inflection_suffixes if len(s) >= 2},
            key=lambda x: (-len(x), x),
        ))
        reg_inf_1char = frozenset(
            s.lower() for s in st.inflection_suffixes if len(s) == 1 and s.lower() not in reg_func_set
        )
        non_entity_set = frozenset(
            u.lower()
            for u in (
                st.connectors
                + st.topic_connectors
                + st.rel_connectors
                + st.neg_units
                + st.inflection_suffixes
                + st.copula_endings
                + st.wh_units
                + st.leading_determiners
                + st.discourse_openers
            )
            if u
        )
        tables = {
            "neg_low": neg_low,
            "strip_tails": strip_tails,
            "strip_tail_set": strip_tail_set,
            "bound_q_set": bound_q_set,
            "multi_neg_low": multi_neg_low,
            "reg_func_set": reg_func_set,
            "one_char_conns": one_char_conns,
            "reg_tails": reg_tails,
            "reg_inf_sorted": reg_inf_sorted,
            "reg_inf_1char": reg_inf_1char,
            "non_entity_set": non_entity_set,
        }
        self._runtime_tables_cache = (key, tables)
        return tables

    def _strip_clause_tails(self, items: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
        tb = self._runtime_tables()
        neg_low = tb["neg_low"]
        tails = tb["strip_tails"]
        tail_set = tb["strip_tail_set"]
        bound_q_set = tb["bound_q_set"]
        out = list(items)
        multi_neg_low = tb["multi_neg_low"]
        while len(out) >= 2:
            cur_joined = "".join(u.lower() for u, _ in out)
            if any(cur_joined.endswith(nu) and len(cur_joined) > len(nu) for nu in multi_neg_low):
                break
            # Longest-first check across contiguous unspaced trailing units (`だ`+`よ` = `だよ`, bound `っけ`)
            popped = False
            max_k = min(4, len(out) - 1)
            for k in range(max_k, 0, -1):
                if k >= 2 and any(sp for _, sp in out[-k + 1:]):
                    continue
                cand = "".join(u.lower() for u, _ in out[-k:])
                is_bound_q = (cand in bound_q_set) and (not out[-k][1])
                rem_len = sum(len(u) for u, _ in out[:-k])
                min_rem = 1 if (k >= 2 or len(cand) >= 2 or is_bound_q) else 2
                if rem_len < min_rem:
                    continue
                if cand in tail_set or is_bound_q:
                    out = out[:-k]
                    popped = True
                    break
            if popped:
                continue
            last_u, last_sp = out[-1]
            last_low = last_u.lower()
            peeled = False
            if not isinstance(self.tokenizer, MinimalSubstitutionTokenizer) and len(last_u) >= 3:
                for t in tails:
                    if len(last_u) - len(t) >= 2 and last_low.endswith(t):
                        out[-1] = (last_u[:-len(t)], last_sp)
                        peeled = True
                        break
            if not peeled:
                break
        return out

    def canonical_element_surface(self, span: str) -> tuple[str, str, int]:
        """Return `(canonical_stem, positive_full_surface, polarity)` in a language-general manner."""
        items = segment_units_with_gaps(span, self.tokenizer, self.tree)
        if not items:
            ck = _canon_key(span)
            return ck, ck, 1

        pol = 1
        items = self._strip_clause_tails(items)
        items = self._strip_leading_determiners(items)
        topic_low_set = {t.lower() for t in self.stats.topic_connectors if t}
        if len(items) >= 2 and items[1][1] and items[0][0].lower() in topic_low_set:
            items = list(items[1:])
            items[0] = (items[0][0], False)
            items = self._strip_leading_determiners(items)

        neg_sorted = sorted({n.lower() for n in self.stats.neg_units if n}, key=lambda s: (-len(s), s))
        neg_set = set(neg_sorted)
        bound_neg_sorted = sorted(
            {n.lower() for n in (self.stats.bound_neg_units or self.stats.neg_units) if n},
            key=lambda s: (-len(s), s),
        )
        inf_sorted = sorted(
            {i.lower() for i in self.stats.inflection_suffixes if i and i.lower() not in {c.lower() for c in self.stats.copula_endings}},
            key=lambda s: (-len(s), s),
        )
        inf_set = set(inf_sorted)

        # Position-independent negation token removal (handles pre-predicate `not` and standalone `ない`)
        has_gaps = any(sp for _, sp in items)
        if has_gaps:
            word_groups: list[list[tuple[str, bool]]] = []
            for idx_i, (u, sp) in enumerate(items):
                if idx_i == 0 or sp or not word_groups:
                    word_groups.append([(u, sp)])
                else:
                    word_groups[-1].append((u, sp))
            rem_items: list[tuple[str, bool]] = []
            stripped_neg = False
            for grp in word_groups:
                w_low = "".join(u for u, _ in grp).lower()
                if not stripped_neg and len(word_groups) >= 2 and w_low in neg_set:
                    pol = -1
                    stripped_neg = True
                    continue
                rem_items.extend(grp)
        else:
            rem_items = []
            stripped_neg = False
            for idx_i, (u, sp) in enumerate(items):
                if not stripped_neg and u.lower() in neg_set and len(items) >= 2:
                    pol = -1
                    stripped_neg = True
                    continue
                rem_items.append((u, sp))
        items = rem_items or items
        if items:
            items[0] = (items[0][0], False)

        # Outside-in agglutinative peeling: if outer converb/tense suffixes (`て`, `た`) cover an inner negator (`ではなくて` -> `ではなく`), peel them first
        if not stripped_neg and not has_gaps and items:
            joined_probe = _join_gap_units(items).lower()
            for inf in inf_sorted:
                if len(joined_probe) > len(inf) + 2 and joined_probe.endswith(inf):
                    cand_pre = joined_probe[:-len(inf)]
                    if any(len(nu) >= 2 and len(cand_pre) > len(nu) and cand_pre.endswith(nu) for nu in bound_neg_sorted):
                        items = segment_units_with_gaps(cand_pre, self.tokenizer, self.tree) or [(cand_pre, False)]
                        break

        # For unspaced/agglutinative predicates where negation attaches at the tail (token-boundary aligned)
        if not stripped_neg and items:
            joined_low = _join_gap_units(items).lower()
            last_low = items[-1][0].lower()
            for nu in bound_neg_sorted:
                if len(nu) < 2 or len(joined_low) <= len(nu) or not joined_low.endswith(nu):
                    continue
                is_exact_tail = any(
                    sum(len(u) for u, _ in items[-k:]) == len(nu)
                    and not (k >= 2 and any(sp for _, sp in items[-k + 1:]))
                    and "".join(u.lower() for u, _ in items[-k:]) == nu
                    for k in range(1, len(items))
                )
                is_last_suffix = len(last_low) > len(nu) and last_low.endswith(nu)
                if not (is_exact_tail or is_last_suffix):
                    continue
                stripped = _strip_punct(joined_low[:-len(nu)])
                if stripped:
                    items = segment_units_with_gaps(stripped, self.tokenizer, self.tree) or [(stripped, False)]
                    pol = -1
                    stripped_neg = True
                    break

        # Peel copula-linker connectors exposed right before negation (`頭足類では` -> `頭足類`)
        if stripped_neg and not has_gaps and items:
            cop_linkers = sorted(
                {c.lower() for c in (self.stats.topic_connectors + self.stats.rel_connectors) if c and not c.isascii()},
                key=len,
                reverse=True,
            )
            cur_s = _join_gap_units(items)
            cop_set = set(cop_linkers)
            changed_l = True
            while changed_l and len(cur_s) >= 2:
                changed_l = False
                for cl in cop_linkers:
                    if len(cur_s) - len(cl) >= 1 and cur_s.lower().endswith(cl):
                        rem_s = cur_s[:-len(cl)]
                        if _is_word_unit(rem_s) and rem_s.lower() not in cop_set:
                            cur_s = rem_s
                            changed_l = True
                            break
            items = segment_units_with_gaps(cur_s, self.tokenizer, self.tree) or [(cur_s, False)]

        pos_surface = _canon_key(_join_gap_units(items))

        # Strip learned inflection endings cleanly: token-level for MinimalSubstitutionTokenizer, fallback slice only for legacy BPE/char
        if items:
            if isinstance(self.tokenizer, MinimalSubstitutionTokenizer):
                while len(items) >= 2 and items[-1][0].lower() in inf_set and sum(len(u) for u, _ in items[:-1]) >= 1:
                    items = items[:-1]
            else:
                flat_len = sum(len(u) for u, _ in items)
                if len(items) >= 2 and items[-1][0].lower() in inf_set and (flat_len - len(items[-1][0])) >= 2:
                    items = items[:-1]
                elif flat_len >= 3:
                    last_u, last_sp = items[-1]
                    last_low = last_u.lower()
                    for inf in inf_sorted:
                        if len(last_u) - len(inf) >= 2 and last_low.endswith(inf):
                            items[-1] = (last_u[:-len(inf)], last_sp)
                            break

        # Peel clause-chaining medial connector at end of unspaced nominal/adjectival predicate (`軟体動物で` -> `軟体動物`)
        if not stripped_neg and not has_gaps and len(items) >= 2:
            medial_rel = {r.lower() for r in self.stats.rel_connectors if len(r) == 1 and not r.isascii()}
            if items[-1][0].lower() in medial_rel and sum(len(u) for u, _ in items[:-1]) >= 2:
                items = items[:-1]
                pos_surface = _canon_key(_join_gap_units(items)) or pos_surface

        stem = _canon_key(_join_gap_units(items))
        fallback = _canon_key(span)
        final_stem = stem or fallback
        final_surface = pos_surface or final_stem
        return final_stem, final_surface, pol

    def canonical_element_stem(self, span: str) -> tuple[str, int]:
        """Language-general stem normalization returning `(canonical_stem, polarity)`."""
        stem, _, pol = self.canonical_element_surface(span)
        return stem, pol

    def _find_best_connector_in_set(
        self,
        clause: str,
        conn_list: list[str],
        *,
        allow_initial: bool = True,
    ) -> tuple[int, str, list[tuple[str, bool]]] | None:
        """Locate primary connector from `conn_list` in gap-preserving unit sequence (`[L, conn, R]` or `[conn, R]`)."""
        clean = _norm_surface(clause)
        if not clean or not conn_list:
            return None
        items = segment_units_with_gaps(clean, self.tokenizer, self.tree)
        if _has_latin_or_spaced_words(clean):
            bonded: list[tuple[str, bool]] = []
            for u, sp in items:
                if bonded and not sp and _is_word_unit(u) and _is_word_unit(bonded[-1][0]):
                    bonded[-1] = (bonded[-1][0] + u, bonded[-1][1])
                else:
                    bonded.append((u, sp))
            # Decompose orthographic `connector + neg_unit` fusions (`cannot == can + not`, `dont == do + dont`)
            conn_low_set = {c.lower() for c in conn_list if c}
            decomp_conns = sorted(
                {c.lower() for c in (list(conn_list) + list(self.stats.connectors)) if c and len(c) >= 2},
                key=len,
                reverse=True,
            )
            neg_low_set = {nu.lower() for nu in self.stats.neg_units if nu}
            unfused: list[tuple[str, bool]] = []
            for bu, bsp in bonded:
                bul = bu.lower()
                split_pair: tuple[str, str] | None = None
                if bul not in conn_low_set and bul not in neg_low_set and len(bul) >= 4:
                    for cl in conn_low_set:
                        if bul.startswith(cl) and bul[len(cl):] in neg_low_set:
                            split_pair = (bu[:len(cl)], bu[len(cl):])
                            break
                if split_pair is None and bul in neg_low_set and len(bul) >= 4:
                    for cl in decomp_conns:
                        if cl in conn_low_set and (
                            (bul.startswith(cl) and 1 <= len(bul) - len(cl) <= 2)
                            or (len(cl) >= 3 and bul.startswith(cl[:-1]) and len(bul) == len(cl) + 1)
                        ):
                            split_pair = (cl, bu)
                            break
                if split_pair is not None:
                    unfused.append((split_pair[0], bsp))
                    unfused.append((split_pair[1], True))
                else:
                    unfused.append((bu, bsp))
            items = unfused
        n = len(items)
        if n < 2:
            return None

        rank_map = {u.lower(): idx for idx, u in enumerate(conn_list) if u}
        discourse_set = {d.lower() for d in self.stats.discourse_openers if d}
        wh_set = {w.lower() for w in self.stats.wh_units if w}
        if not _has_latin_or_spaced_words(clean) and isinstance(self.tokenizer, MinimalSubstitutionTokenizer):
            social_set = {s.lower() for s in self.stats.social_prototypes if s}
            all_conn_low = {c.lower() for c in self.stats.connectors if c}
            one_char_conns = [c for c in conn_list if len(c) == 1]
            expanded_items: list[tuple[str, bool]] = []
            for idx_i, (u, sp) in enumerate(items):
                peeled = False
                ul_i = u.lower()
                if (
                    len(u) >= 2
                    and ul_i not in rank_map
                    and ul_i not in discourse_set
                    and ul_i not in social_set
                    and u[0].lower() in one_char_conns
                    and (
                        u[1:].lower() in wh_set
                        or any(u[1:].lower().startswith(w) for w in wh_set if len(w) >= 2)
                    )
                ):
                    wh_tail_sub = segment_units_with_gaps(u[1:], self.tokenizer, self.tree)
                    if wh_tail_sub:
                        expanded_items.append((u[0], sp))
                        wh_tail_sub[0] = (wh_tail_sub[0][0], False)
                        expanded_items.extend(wh_tail_sub)
                        continue
                if (
                    len(u) >= 3
                    and ul_i not in rank_map
                    and ul_i not in discourse_set
                    and ul_i not in social_set
                    and ul_i not in wh_set
                ):
                    split_conn_wh = False
                    for c in one_char_conns:
                        pos_c = u.find(c, 1, len(u) - 1)
                        while pos_c > 0:
                            lhs_u, rhs_u = u[:pos_c], u[pos_c + 1:]
                            if (
                                lhs_u.lower() not in social_set
                                and lhs_u.lower() not in wh_set
                                and rhs_u.lower() in wh_set
                            ):
                                lhs_sub = segment_units_with_gaps(lhs_u, self.tokenizer, self.tree)
                                rhs_sub = segment_units_with_gaps(rhs_u, self.tokenizer, self.tree)
                                if lhs_sub and rhs_sub:
                                    lhs_sub[0] = (lhs_sub[0][0], sp)
                                    rhs_sub[0] = (rhs_sub[0][0], False)
                                    expanded_items.extend(lhs_sub)
                                    expanded_items.append((c, False))
                                    expanded_items.extend(rhs_sub)
                                    split_conn_wh = True
                                    break
                            pos_c = u.find(c, pos_c + 1, len(u) - 1)
                        if split_conn_wh:
                            break
                    if split_conn_wh:
                        continue
                if (
                    idx_i < len(items) - 1
                    and len(u) >= 3
                    and ul_i not in rank_map
                    and ul_i not in social_set
                    and ul_i not in discourse_set
                    and ul_i not in wh_set
                ):
                    for c in one_char_conns:
                        stem_cand = u[:-1]
                        stem_low = stem_cand.lower()
                        if (
                            u.endswith(c)
                            and (len(stem_cand) >= 2 or (idx_i >= 1 and not stem_cand.isascii() and _is_word_unit(stem_cand)))
                            and stem_low not in social_set
                            and stem_low not in wh_set
                            and stem_low not in all_conn_low
                        ):
                            stem_sub = segment_units_with_gaps(u[:-1], self.tokenizer, self.tree)
                            if stem_sub:
                                stem_sub[0] = (stem_sub[0][0], sp)
                                expanded_items.extend(stem_sub)
                                expanded_items.append((c, False))
                                peeled = True
                                break
                if not peeled:
                    expanded_items.append((u, sp))
            items = expanded_items
            n = len(items)

        low_start = {u.lower() for u in self.stats.low_start_units if u}
        rel_conn_low = {r.lower() for r in self.stats.rel_connectors if r}
        neg_unit_low = {nu.lower() for nu in self.stats.neg_units if nu}
        anaph_low = {p.lower() for p in self.stats.anaphoric_pronouns if p}
        best: tuple[float, int, str] | None = None
        for idx, (u, sp_before) in enumerate(items):
            ul = u.lower()
            if ul not in rank_map:
                continue
            if idx > 0 and not items[idx][1] and (items[idx - 1][0].lower() + ul) in discourse_set:
                continue
            if (
                not items[idx][1]
                and idx >= 1
                and (
                    (
                        idx >= 2
                        and items[idx - 1][0].lower() in anaph_low
                        and items[idx - 2][0].lower() in (rel_conn_low | rank_map.keys())
                    )
                    or any(
                        items[idx - 1][0].lower() == rc + ap
                        for rc in (rel_conn_low | rank_map.keys()) if rc
                        for ap in anaph_low if ap
                    )
                )
            ):
                continue
            if (
                idx >= 2
                and idx + 1 < n
                and not items[idx][1]
                and items[idx - 1][0].lower() in rel_conn_low
                and any(
                    items[idx + 1][0].lower() == nu or items[idx + 1][0].lower().startswith(nu)
                    for nu in neg_unit_low if len(nu) >= 2
                )
            ):
                continue
            if idx + 1 < n and not items[idx + 1][1] and len(items[idx + 1][0]) == 1 and not items[idx + 1][0].isdigit() and items[idx + 1][0].lower() in low_start:
                continue
            # Require whole-word boundary on ASCII tokens (no accidental split inside an identifier when an adjacent subword attaches)
            if idx + 1 < n and not items[idx + 1][1] and all("a" <= c.lower() <= "z" for c in u):
                continue
            if idx > 0 and not sp_before and all("a" <= c.lower() <= "z" for c in u):
                continue
            norm_rank = 1.0 - (rank_map[ul] / max(1, len(rank_map)))
            if 0 < idx < n - 1:
                pos_pen = abs(idx / n - 0.35)
                left_cand = _canon_key(_join_gap_units(self._strip_clause_tails(self._strip_leading_determiners(items[:idx]))))
                left_known = bool(left_cand and left_cand in self.registry.surface_to_concept)
                score = 4.0 * norm_rank + 1.0 - 2.0 * pos_pen + (1.5 if left_known else 0.0)
                if best is None or score > best[0]:
                    best = (score, idx, u)
            elif idx == 0 and allow_initial and n >= 3:
                score = 4.0 * norm_rank - 0.5
                if best is None or score > best[0]:
                    best = (score, idx, u)
        if best is None:
            return None
        return best[1], best[2], items

    def _find_best_connector_units(self, clause: str) -> tuple[int, str, list[tuple[str, bool]]] | None:
        """Locate primary topic/subject connector in gap-preserving unit sequence."""
        return self._find_best_connector_in_set(clause, self.stats.topic_connectors, allow_initial=True)

    def _find_best_rel_connector_units(self, clause: str) -> tuple[int, str, list[tuple[str, bool]]] | None:
        """Locate medial oblique/relational connector inside a predicate span."""
        return self._find_best_connector_in_set(clause, self.stats.rel_connectors, allow_initial=False)

    def _content_tokens_for_registry(self, surface: str) -> list[str]:
        """Extract normalized language-agnostic non-function content tokens from `surface`."""
        clean = _norm_surface(surface)
        if not clean:
            return []
        items = segment_units_with_gaps(clean, self.tokenizer, self.tree)
        if not items:
            return []
        items = self._strip_clause_tails(self._strip_leading_determiners(items))
        if not items:
            return []
        tb = self._runtime_tables()
        func_set = tb["reg_func_set"]
        one_char_conns = tb["one_char_conns"]
        tails = tb["reg_tails"]
        inf_sorted = tb["reg_inf_sorted"]
        inf_1char = tb["reg_inf_1char"]

        runs: list[list[str]] = []
        cur_run: list[str] = []
        for u, sp in items:
            if not _is_word_unit(u):
                if cur_run:
                    runs.append(cur_run)
                    cur_run = []
                continue
            ul = u.lower()
            if sp and cur_run:
                runs.append(cur_run)
                cur_run = [ul]
            else:
                cur_run.append(ul)
        if cur_run:
            runs.append(cur_run)

        tokens: list[str] = []
        subword_cjk = (not _has_latin_or_spaced_words(clean)) and isinstance(self.tokenizer, MinimalSubstitutionTokenizer)
        for run in runs:
            has_inner_func = (len(run) >= 2 and any(u in func_set for u in run)) or any(
                len(u) >= 3 and any(u.find(c, 1, len(u) - 1) > 0 for c in one_char_conns)
                for u in run
            ) or (
                subword_cjk
                and any(
                    len(u) >= 2 and any(u.endswith(c) and (len(u[:-1]) >= 2 or not u[:-1].isascii()) for c in one_char_conns)
                    for u in run
                )
            ) or (
                subword_cjk
                and any(
                    idx > 0 and len(u) >= 3 and any(u.startswith(c) and u[1:] not in func_set for c in one_char_conns)
                    for idx, u in enumerate(run)
                )
            )
            is_multi_subword = subword_cjk and sum(1 for u in run if len(u) >= 2) >= 2
            if has_inner_func or is_multi_subword:
                pieces: list[str] = []
                for run_idx, ul in enumerate(run):
                    if ul in func_set:
                        continue
                    split_done = False
                    if len(ul) >= 3:
                        for c in one_char_conns:
                            pos = ul.find(c, 1, len(ul) - 1)
                            if pos > 0:
                                a, b = ul[:pos], ul[pos + 1:]
                                if a and a not in func_set:
                                    pieces.append(a)
                                if b and b not in func_set:
                                    pieces.append(b)
                                split_done = True
                                break
                    if not split_done and subword_cjk and len(ul) >= 2:
                        for c in one_char_conns:
                            if ul.endswith(c) and (len(ul[:-1]) >= 2 or not ul[:-1].isascii()) and ul[:-1] not in func_set:
                                pieces.append(ul[:-1])
                                split_done = True
                                break
                    if not split_done and subword_cjk and run_idx > 0 and len(ul) >= 3:
                        for c in one_char_conns:
                            if ul.startswith(c) and ul[1:] not in func_set:
                                pieces.append(ul[1:])
                                split_done = True
                                break
                    if not split_done:
                        pieces.append(ul)
                for p in pieces:
                    if p in func_set:
                        continue
                    cur = p
                    for t in tails:
                        if len(cur) > len(t) and cur.endswith(t) and len(cur) - len(t) >= 2:
                            cur = cur[:-len(t)]
                            break
                    if cur and cur not in func_set and _is_word_unit(cur):
                        for sub_dp in re.findall(r"\d+|[^\d]+", cur):
                            if sub_dp and sub_dp not in func_set and _is_word_unit(sub_dp):
                                tokens.append(sub_dp)
            else:
                word = "".join(run)
                if not word or word in func_set:
                    continue
                stemmed = word
                for inf in inf_sorted:
                    if len(stemmed) - len(inf) >= 3 and stemmed.endswith(inf):
                        stemmed = stemmed[:-len(inf)]
                        break
                # NOTE(interim Stage 2A): whitespace-delimiter check; to be replaced in Stage 2B by learned contextual extraction.
                if (" " not in clean) and len(stemmed) >= 2 and inf_1char and stemmed[-1] in inf_1char:
                    cand_st1 = stemmed[:-1]
                    if cand_st1 and cand_st1 not in func_set:
                        stemmed = cand_st1
                if subword_cjk and len(stemmed) >= 2:
                    for c in one_char_conns:
                        if stemmed.endswith(c) and (len(stemmed[:-1]) >= 2 or not stemmed[:-1].isascii()) and stemmed[:-1] not in func_set:
                            stemmed = stemmed[:-len(c)]
                            break
                for sub_dp in re.findall(r"\d+|[^\d]+", stemmed):
                    if (len(sub_dp) >= 2 or sub_dp.isdigit() or not sub_dp.isascii()) and sub_dp not in func_set and _is_word_unit(sub_dp):
                        tokens.append(sub_dp)
        return list(dict.fromkeys(tokens))

    def _get_or_create_concept(self, surface: str) -> int:
        cid = self.registry.get_or_create_concept(surface)
        self.registry.register_concept_tokens(cid, self._content_tokens_for_registry(surface))
        return cid

    def _register_element_with_tokens(
        self,
        stem: str,
        el_surf: str,
        *,
        pol: int = 1,
        raw_pred: str = "",
    ) -> int:
        el_id = self.registry.get_or_create_element(stem)
        self.registry.register_element_surface(el_id, el_surf, prefer=(pol >= 0))
        self.registry.register_element_tokens(el_id, self._content_tokens_for_registry(raw_pred or el_surf))
        return el_id

    def _emit_relational_if_possible(
        self,
        *,
        ent_id: int | None,
        pred_raw: str,
        is_q: bool,
        neural_act: int | None,
        speaker_id: int,
        turn_id: int,
        doc_id: str,
        clause_raw: str,
        props: list[Proposition],
        allow_topic_fallback: bool = False,
        utterance_id: int = 0,
    ) -> bool:
        """Emit relational `(ent_id, rel_el, target)` if `pred_raw` cleanly splits via `rel_connectors` (SOV/SVO neutral)."""
        sub_split = self._find_best_rel_connector_units(pred_raw)
        if sub_split is None and allow_topic_fallback:
            sub_split = self._find_best_connector_units(pred_raw)
        if sub_split is None or sub_split[0] <= 0:
            return False
        s_idx, _, r_items = sub_split
        lhs_items = self._strip_leading_determiners(self._strip_clause_tails(r_items[:s_idx]))
        rhs_items = list(r_items[s_idx + 1:])
        if rhs_items:
            rhs_items[0] = (rhs_items[0][0], False)
        rhs_clean_items = self._strip_leading_determiners(self._strip_clause_tails(rhs_items))
        lhs_raw = _join_gap_units(lhs_items)
        rhs_raw = _join_gap_units(rhs_items)
        if not lhs_raw or not rhs_raw:
            return False

        # SVO spaced phrases put head predicate before preposition (`pump blood to gills`); SOV puts target first (`鰓に血液を送る`)
        if _has_latin_or_spaced_words(pred_raw):
            rel_pred_raw = lhs_raw
            target_surf = _join_gap_units(rhs_clean_items)
        else:
            target_surf = lhs_raw
            rel_pred_raw = rhs_raw

        if len(_canon_key(rel_pred_raw)) < 2 or not self._content_tokens_for_registry(rel_pred_raw):
            return False

        if is_q and self._detect_wh(target_surf) is not None:
            el_stem, el_surf, _ = self.canonical_element_surface(rel_pred_raw)
            el_id = self._register_element_with_tokens(el_stem, el_surf, pol=1, raw_pred=rel_pred_raw)
            props.append(Proposition(
                speech_act=ACT_ASK_WH,
                entity_id=ent_id,
                element_id=el_id,
                polarity=0,
                speaker_id=speaker_id,
                turn_id=turn_id,
                doc_id=doc_id,
                raw_text=clause_raw,
                surface_element=el_surf,
                utterance_id=utterance_id,
            ))
            return True

        target_ck = _canon_key(target_surf)
        if not target_ck or not self._is_valid_concept_surface(target_ck):
            return False
        target_id = self._get_or_create_concept(target_ck)
        el_stem, el_surf, pol = self.canonical_element_surface(rel_pred_raw)
        el_id = self._register_element_with_tokens(el_stem, el_surf, pol=pol, raw_pred=rel_pred_raw)
        is_neg_invite_rel = bool(is_q and pol < 0 and neural_act == ACT_INVITE)
        act = ACT_INVITE if is_neg_invite_rel else (ACT_ASK_YN if is_q else (ACT_REVISE if (not is_q and neural_act == ACT_REVISE) else ACT_ASSERT))
        props.append(Proposition(
            speech_act=act,
            entity_id=ent_id,
            element_id=el_id,
            polarity=0 if (is_neg_invite_rel or (is_q and pol > 0)) else pol,
            target_entity_id=target_id,
            speaker_id=speaker_id,
            turn_id=turn_id,
            doc_id=doc_id,
            raw_text=clause_raw,
            surface_element=el_surf,
            utterance_id=utterance_id,
        ))
        return True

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
        matched_known = False
        for k in range(len(trimmed) - 1, 0, -1):
            if k < len(trimmed) and not trimmed[k][1]:
                continue
            cand = _canon_key(_join_gap_units(trimmed[:k]))
            if cand in self.registry.surface_to_concept:
                best_k = k
                matched_known = True
                break
        if not matched_known:
            while best_k < len(trimmed) - 1 and not self._is_valid_concept_surface(_join_gap_units(trimmed[:best_k])):
                trimmed = list(trimmed[best_k:])
                trimmed[0] = (trimmed[0][0], False)
                w_end = 1
                while w_end < len(trimmed) and not trimmed[w_end][1]:
                    w_end += 1
                best_k = min(w_end, len(trimmed) - 1) if w_end < len(trimmed) else 1
        right = list(trimmed[best_k:])
        if right:
            right[0] = (right[0][0], False)
        return trimmed[:best_k], right

    def _detect_wh(self, text: str) -> str | None:
        units = [u.lower() for u in segment_units(text, self.tokenizer, self.tree)]
        bonded_words: list[str] = []
        for u, sp in segment_units_with_gaps(text, self.tokenizer, self.tree):
            ul = u.lower()
            if bonded_words and not sp:
                bonded_words[-1] = bonded_words[-1] + ul
            else:
                bonded_words.append(ul)
        wh_set = self._filtered_wh_units()
        for w in wh_set:
            if w in units or w in bonded_words:
                return w
        clean_low = _canon_key(text)
        for w in wh_set:
            if w and not w.isascii() and w in clean_low:
                return w
        return None

    def _extract_neural_act(
        self,
        text: str,
        lm: ProtoMindLM | None,
        projector: WorkspaceProjector | None,
        vocab: AnySubwordTokenizer | CharVocab | None,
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

    def _is_valid_concept_surface(self, surf: str) -> bool:
        """Reject closed-class function words/copulas/discourse markers and empty-content strings as concept names."""
        ck = _canon_key(surf)
        if not ck:
            return False
        non_entity_set = self._runtime_tables()["non_entity_set"]
        if ck in non_entity_set:
            return False
        return bool(self._content_tokens_for_registry(ck))

    def _any_known_match(self, surf: str, core: ProtoMindCore | None) -> bool:
        ck = _canon_key(surf)
        if not ck:
            return False
        if ck in self.registry.surface_to_concept or ck in self.registry.surface_to_element:
            return True
        if core is not None and core.desk.active_entity_id is not None:
            return True
        return False

    def _known_concept_hit(
        self,
        items_list: list[tuple[str, bool]],
        *,
        core: ProtoMindCore | None = None,
    ) -> tuple[int, int, int] | None:
        """Find longest/earliest known concept in `items_list`, returning `(concept_id, start_idx, end_idx)`."""
        if not items_list or not self.registry.surface_to_concept:
            return None
        particle_set = {
            u.lower()
            for u in (
                self.stats.connectors
                + self.stats.topic_connectors
                + self.stats.rel_connectors
                + self.stats.copula_endings
                + self.stats.question_endings
            )
            if u
        }
        has_gaps = any(sp for _, sp in items_list)
        best_hit: tuple[int, int, int, int] | None = None
        for i_s in range(len(items_list)):
            if has_gaps and i_s > 0 and not items_list[i_s][1]:
                continue
            for j_s in range(len(items_list), i_s, -1):
                if has_gaps and j_s < len(items_list) and not items_list[j_s][1]:
                    continue
                cand = _canon_key(_join_gap_units(items_list[i_s:j_s]))
                if not cand or not self._is_valid_concept_surface(cand):
                    continue
                cid = self.registry.surface_to_concept.get(cand)
                if cid is None:
                    for k_surf, k_cid in self.registry.surface_to_concept.items():
                        if (
                            min(len(cand), len(k_surf)) >= 4
                            and abs(len(cand) - len(k_surf)) <= 3
                            and (cand.startswith(k_surf) or k_surf.startswith(cand))
                        ):
                            cid = k_cid
                            break
                        if (
                            len(k_surf) >= 2
                            and len(cand) > len(k_surf)
                            and cand.startswith(k_surf)
                            and cand[len(k_surf):] in particle_set
                        ):
                            cid = k_cid
                            break
                if cid is not None:
                    span_len = j_s - i_s
                    has_ltm_claims = int(
                        core is not None
                        and (bool(core.ltm.entity_elements.get(cid)) or bool(core.ltm.is_a.get(cid)))
                    )
                    cand_score = (has_ltm_claims, span_len) if core is not None else (0, span_len)
                    if best_hit is None or cand_score > best_hit[0]:
                        best_hit = (cand_score, cid, i_s, j_s)
                    break
        if best_hit is None:
            return None
        return best_hit[1], best_hit[2], best_hit[3]

    def _split_coordinated_subject_items(
        self,
        subj_items: list[tuple[str, bool]],
    ) -> list[list[tuple[str, bool]]] | None:
        """Split a coordinated subject span `[Det?] NP1 conj NP2` into `[NP1_items, NP2_items]` via unsupervised linkers."""
        cleaned = self._strip_clause_tails(self._strip_leading_determiners(subj_items))
        if len(cleaned) < 3 or len(cleaned) > 12:
            return None
        full_ck = _canon_key(_join_gap_units(cleaned))
        if full_ck and full_ck in self.registry.surface_to_concept:
            return None
        coord_toks = {c.lower() for c in self.stats.clause_conjunctions if c}
        coord_toks -= {t.lower() for t in self.stats.topic_connectors if t}
        coord_toks -= {w.lower() for w in self.stats.wh_units if w}
        if not coord_toks:
            return None
        # NOTE(interim Stage 2A): whitespace-delimiter check will be replaced in Stage 2B by learned contextual extraction.
        spaced = any(sp for _, sp in cleaned)

        # Expand single-token unspaced coordinator attachments (`シロアルファと` -> `シロアルファ`, `と`)
        work_items = list(cleaned)
        if not spaced and isinstance(self.tokenizer, MinimalSubstitutionTokenizer):
            one_coord = [c for c in coord_toks if len(c) == 1]
            exp_w: list[tuple[str, bool]] = []
            for idx_w, (uw, spw) in enumerate(work_items):
                peel_c = False
                if 0 <= idx_w < len(work_items) - 1 and len(uw) >= 3 and uw.lower() not in coord_toks:
                    for oc in one_coord:
                        if uw.endswith(oc) and len(uw[:-1]) >= 2:
                            exp_w.extend([(uw[:-1], spw), (oc, False)])
                            peel_c = True
                            break
                if not peel_c:
                    exp_w.append((uw, spw))
            work_items = exp_w

        topic_set_low = {t.lower() for t in self.stats.topic_connectors if t}
        for ci in range(1, len(work_items) - 1):
            cu = work_items[ci][0].lower()
            if cu not in coord_toks:
                continue
            if spaced and (not work_items[ci][1] or not work_items[ci + 1][1]):
                continue
            lhs = self._strip_clause_tails(self._strip_leading_determiners(work_items[:ci]))
            rhs_raw_it = list(work_items[ci + 1 :])
            rhs_raw_it[0] = (rhs_raw_it[0][0], False)
            rhs = self._strip_clause_tails(self._strip_leading_determiners(rhs_raw_it))
            if not lhs or not rhs:
                continue
            # Structural outer-quantifier trim: `[w0 + NP1] conj [NP2]` where `len(NP1) == len(NP2)` (e.g. `Both [A X] and [B X]`)
            if spaced and len(lhs) >= 2 and len(lhs) == len(rhs) + 1:
                if lhs[-1][0].lower() == rhs[-1][0].lower():
                    lhs = list(lhs[1:])
                    lhs[0] = (lhs[0][0], False)
            s_a = _canon_key(_join_gap_units(lhs))
            s_b = _canon_key(_join_gap_units(rhs))
            if not s_a or not s_b or s_a == s_b:
                continue
            if any(u.lower() in topic_set_low for u, _ in lhs + rhs):
                continue
            if (not spaced) and (len(s_a) < 2 or len(s_b) < 2):
                continue
            if self._is_valid_concept_surface(s_a) and self._is_valid_concept_surface(s_b):
                return [lhs, rhs]
        return None

    def extract_propositions(
        self,
        text: str,
        *,
        speaker_id: int = 0,
        turn_id: int = 0,
        doc_id: str = "chat",
        lm: ProtoMindLM | None = None,
        projector: WorkspaceProjector | None = None,
        vocab: AnySubwordTokenizer | CharVocab | None = None,
        device: torch.device | None = None,
        core: ProtoMindCore | None = None,
    ) -> list[Proposition]:
        clauses = self._split_clauses_with_punct_info(text)
        props: list[Proposition] = []
        utterance_topic_id: int | None = None
        sentence_sub_attr: str = ""
        prev_sent_topic_id: int | None = None
        prev_sent_idx: int | None = None
        sent_had_disc_shift: bool = False
        disc_shift_sents: set[int] = set()
        _prev_prop_start: int = len(props)
        _prev_meta_si: int = -1
        _prev_meta_sh: bool = False
        self._utterance_seq += 1
        cur_utt_id = self._utterance_seq
        conn_all_set = {c.lower() for c in self.stats.connectors if c}
        topic_set_low = {t.lower() for t in self.stats.topic_connectors if t}
        wh_set_low = {w.lower() for w in self.stats.wh_units[:36] if w}
        clause_conj_set = {c.lower() for c in self.stats.clause_conjunctions if c}
        anaph_pron_set = {p.lower() for p in self.stats.anaphoric_pronouns if p}
        coord_strip_set = (conn_all_set | clause_conj_set) - topic_set_low - wh_set_low
        pure_disc_set = ({d.lower() for d in self.stats.discourse_openers if d}) - topic_set_low - wh_set_low
        active_disc_sorted = sorted({d for d in pure_disc_set if len(d) >= 2}, key=len, reverse=True)
        q_sent_indices = {
            s_i
            for cl_r, iq_p, no_q_p, s_i in clauses
            if iq_p or (
                not no_q_p
                and any(_canon_key(cl_r).endswith(qe.lower()) for qe in self.stats.question_endings[:5] if qe)
            )
        }

        for clause_raw, is_q_punct, has_explicit_non_q_punct, sent_idx in clauses:
            if _prev_meta_si >= 0:
                for _p_m in props[_prev_prop_start:]:
                    _p_m.sent_idx = _prev_meta_si
                    if _prev_meta_sh and _p_m.entity_id is None:
                        _p_m.block_zero_anaphora = True
            _prev_prop_start = len(props)
            if prev_sent_idx is not None and sent_idx != prev_sent_idx:
                if utterance_topic_id is not None:
                    prev_sent_topic_id = utterance_topic_id
                utterance_topic_id = None
                sentence_sub_attr = ""
                sent_had_disc_shift = False
            prev_sent_idx = sent_idx
            _prev_meta_si = sent_idx
            _prev_meta_sh = sent_had_disc_shift
            clean = _norm_surface(clause_raw)
            if not clean:
                continue
            raw_low_init = _canon_key(clean)
            clause_had_disc_shift = any(
                raw_low_init == d_op or raw_low_init.startswith(d_op)
                for d_op in pure_disc_set if len(d_op) >= 2
            )
            if clause_had_disc_shift:
                prev_sent_topic_id = None
                sent_had_disc_shift = True
                disc_shift_sents.add(sent_idx)
                _prev_meta_sh = True
            neural_act = self._extract_neural_act(clause_raw, lm, projector, vocab, device)
            spaced = _has_latin_or_spaced_words(clean)
            clean_items = segment_units_with_gaps(clean, self.tokenizer, self.tree)
            units = [u for u, _ in clean_items if _is_word_unit(u)]
            is_q = is_q_punct or (
                not has_explicit_non_q_punct
                and any(
                    (units and units[-1].lower() == qe.lower()) or (not spaced and clean.endswith(qe))
                    for qe in self.stats.question_endings[:5] if qe
                )
            )
            if not is_q and sent_idx in q_sent_indices and self._detect_wh(clean) is not None:
                is_q = True
            if clean_items:
                active_strip_set = pure_disc_set if is_q else (pure_disc_set | coord_strip_set)
                strip_multi_sorted = sorted({d for d in active_strip_set if len(d) >= 2}, key=len, reverse=True)
                orig_clean, orig_items = clean, list(clean_items)
                # Strip leading discourse_openers & (on declaratives) coordinating openers
                while clean_items:
                    cur_low = _canon_key(_join_gap_units(clean_items))
                    stripped_lead = False
                    if cur_low in active_strip_set:
                        clean_items = []
                        stripped_lead = True
                        break
                    for d_op in strip_multi_sorted:
                        if cur_low.startswith(d_op) and len(cur_low) > len(d_op):
                            after_op = cur_low[len(d_op):]
                            if (spaced and after_op.startswith(" ")) or (not spaced):
                                rem_txt = _norm_surface(clean[len(d_op):])
                                if rem_txt:
                                    cand_its = segment_units_with_gaps(rem_txt, self.tokenizer, self.tree)
                                    if cand_its and cand_its[0][0].lower() not in topic_set_low:
                                        clean = rem_txt
                                        clean_items = cand_its
                                        stripped_lead = True
                                        break
                    if not stripped_lead and len(clean_items) >= 2 and clean_items[0][0].lower() in active_strip_set and (
                        clean_items[1][1] or clean_items[1][0].lower() not in topic_set_low
                    ):
                        clean_items = list(clean_items[1:])
                        clean_items[0] = (clean_items[0][0], False)
                        clean = _join_gap_units(clean_items)
                        stripped_lead = True
                    if not stripped_lead:
                        break
                if not clean_items:
                    if not is_q:
                        props.append(Proposition(
                            ACT_SOCIAL, speaker_id=speaker_id, turn_id=turn_id, doc_id=doc_id,
                            raw_text=clause_raw, utterance_id=cur_utt_id,
                        ))
                        continue
                    clean, clean_items = orig_clean, orig_items
                # Strip parenthetical clause-internal discourse_openers immediately following a connector (`タコって実は...`)
                clean_low = clean.lower()
                for d_op in active_disc_sorted:
                    if spaced and f" {d_op} " in clean_low:
                        pos_d = clean_low.find(f" {d_op} ")
                        clean = _norm_surface(clean[:pos_d] + clean[pos_d + 1 + len(d_op):])
                        clean_items = segment_units_with_gaps(clean, self.tokenizer, self.tree)
                        clean_low = clean.lower()
                    elif not spaced:
                        pos_d = clean_low.find(d_op)
                        if pos_d > 0 and len(clean_low) - (pos_d + len(d_op)) >= 3:
                            pre_d = clean_low[:pos_d]
                            if any(pre_d.endswith(c) for c in conn_all_set if c):
                                clean = _norm_surface(clean[:pos_d] + clean[pos_d + len(d_op):])
                                clean_items = segment_units_with_gaps(clean, self.tokenizer, self.tree)
                                clean_low = clean.lower()
                if not spaced and len(clean_items) >= 3:
                    for k_da in range(0, len(clean_items) - 1):
                        if clean_items[k_da + 1][0].lower() in topic_set_low and not clean_items[k_da + 1][1]:
                            if (
                                k_da >= 1
                                and clean_items[k_da - 1][0].lower() in conn_all_set
                                and clean_items[k_da][0].lower() in anaph_pron_set
                            ):
                                clean_items = list(clean_items[:k_da]) + list(clean_items[k_da + 2:])
                                clean = _join_gap_units(clean_items)
                                break
                            u_ka = clean_items[k_da][0].lower()
                            matched_rc = next(
                                (
                                    rc
                                    for rc in conn_all_set if rc
                                    for ap in anaph_pron_set if ap
                                    if u_ka == rc + ap
                                ),
                                None,
                            )
                            if matched_rc is not None:
                                clean_items = (
                                    list(clean_items[:k_da])
                                    + [(matched_rc, clean_items[k_da][1])]
                                    + list(clean_items[k_da + 2:])
                                )
                                clean = _join_gap_units(clean_items)
                                break
                spaced = _has_latin_or_spaced_words(clean)
                units = [u for u, _ in clean_items if _is_word_unit(u)]

            if not is_q and _canon_key(clean) in self.stats.social_prototypes:
                act_s = neural_act if neural_act in (ACT_SOCIAL, ACT_INVITE) else ACT_SOCIAL
                props.append(Proposition(
                    act_s, speaker_id=speaker_id, turn_id=turn_id, doc_id=doc_id,
                    raw_text=clause_raw, utterance_id=cur_utt_id,
                ))
                continue

            wh_hit = self._detect_wh(clean)
            split = self._find_best_connector_units(clean)
            split_from_rel = False
            if split is None and utterance_topic_id is None and not spaced:
                rel_split = self._find_best_rel_connector_units(clean)
                if rel_split is not None and rel_split[0] > 0:
                    lhs_rel = rel_split[2][:rel_split[0]]
                    lhs_str = _join_gap_units(lhs_rel)
                    if (
                        self._detect_wh(lhs_str) is not None
                        or self._known_concept_hit(lhs_rel) is not None
                        or core is None
                        or core.desk.active_entity_id is None
                    ):
                        split = rel_split
                        split_from_rel = True

            # Treat clause-initial SVO verb/aux (`c_idx == 0`) as VP continuation (pro-drop) when NOT a question!
            omitted_subj = (split is None) or (split[0] == 0 and not is_q)
            if omitted_subj:
                ck = _canon_key(clean)
                is_proto = ck in self.stats.social_prototypes
                if not is_q and (
                    is_proto or (neural_act in (ACT_SOCIAL, ACT_INVITE) and not self._any_known_match(ck, core))
                ):
                    act = neural_act if neural_act in (ACT_SOCIAL, ACT_INVITE) else ACT_SOCIAL
                    props.append(Proposition(
                        act, speaker_id=speaker_id, turn_id=turn_id, doc_id=doc_id,
                        raw_text=clause_raw, utterance_id=cur_utt_id,
                    ))
                    continue

                pred_clean = clean
                if split is not None and split[0] == 0:
                    pred_clean = _join_gap_units(split[2][1:]) or clean
                extra_omit_ent_ids: list[int] = []
                emb_omit = self._known_concept_hit(clean_items, core=core) if (utterance_topic_id is None or not is_q) else None
                if emb_omit is not None and utterance_topic_id is not None:
                    if not (emb_omit[1] == 0 or (spaced and emb_omit[1] == 1 and clean_items[0][0].lower() not in self.registry.surface_to_concept)):
                        emb_omit = None
                if emb_omit is not None:
                    utterance_topic_id = emb_omit[0]
                    if split is None and emb_omit[1] <= 1 and 0 < emb_omit[2] < len(clean_items):
                        rem_p = list(clean_items[emb_omit[2]:])
                        rem_p[0] = (rem_p[0][0], False)
                        rem_txt = _join_gap_units(rem_p).strip()
                        if rem_txt:
                            pred_clean = rem_txt
                elif (
                    split is None
                    and spaced
                    and not is_q
                    and utterance_topic_id is None
                    and (core is None or core.desk.active_entity_id is None)
                ):
                    rel_svo = self._find_best_rel_connector_units(clean)
                    if rel_svo is not None and rel_svo[0] >= 2:
                        r_idx_svo, _, r_items_svo = rel_svo
                        subj_vp = self._strip_leading_determiners(r_items_svo[:r_idx_svo])
                        coord_svo_done = False
                        if len(subj_vp) >= 4:
                            for sci in range(1, len(subj_vp) - 1):
                                if subj_vp[sci][0].lower() in clause_conj_set:
                                    lhs_svo = self._strip_leading_determiners(subj_vp[:sci])
                                    rhs_svo_tail = list(subj_vp[sci + 1 :])
                                    if rhs_svo_tail:
                                        rhs_svo_tail[0] = (rhs_svo_tail[0][0], False)
                                    rhs_svo_tail = self._strip_leading_determiners(rhs_svo_tail)
                                    np_len = max(1, len(lhs_svo) - 1) if len(lhs_svo) >= 2 else len(lhs_svo)
                                    if (
                                        len(lhs_svo) >= 2
                                        and len(rhs_svo_tail) > np_len
                                        and lhs_svo[-1][0].lower() == rhs_svo_tail[np_len - 1][0].lower()
                                    ):
                                        lhs_svo = list(lhs_svo[1:])
                                        lhs_svo[0] = (lhs_svo[0][0], False)
                                    np_a_items = lhs_svo
                                    np_b_len = min(len(np_a_items), max(1, len(rhs_svo_tail) - 1))
                                    np_b_items = rhs_svo_tail[:np_b_len]
                                    verb_tail_svo = list(rhs_svo_tail[np_b_len:]) + list(r_items_svo[r_idx_svo:])
                                    sa_svo = _canon_key(_join_gap_units(np_a_items))
                                    sb_svo = _canon_key(_join_gap_units(np_b_items))
                                    if (
                                        sa_svo
                                        and sb_svo
                                        and sa_svo not in anaph_pron_set
                                        and sb_svo not in anaph_pron_set
                                        and self._is_valid_concept_surface(sa_svo)
                                        and self._is_valid_concept_surface(sb_svo)
                                        and verb_tail_svo
                                    ):
                                        cid_a_svo = self._get_or_create_concept(sa_svo)
                                        cid_b_svo = self._get_or_create_concept(sb_svo)
                                        utterance_topic_id = cid_a_svo
                                        extra_omit_ent_ids.append(cid_b_svo)
                                        verb_tail_svo[0] = (verb_tail_svo[0][0], False)
                                        vt_txt = _join_gap_units(verb_tail_svo).strip()
                                        if vt_txt:
                                            pred_clean = vt_txt
                                        coord_svo_done = True
                                        break
                        if not coord_svo_done and len(subj_vp) >= 2:
                            svo_subj = _canon_key(subj_vp[0][0])
                            if svo_subj and svo_subj not in anaph_pron_set and self._is_valid_concept_surface(svo_subj):
                                utterance_topic_id = self._get_or_create_concept(svo_subj)
                                rem_svo = list(subj_vp[1:]) + list(r_items_svo[r_idx_svo:])
                                rem_svo[0] = (rem_svo[0][0], False)
                                rem_svo_txt = _join_gap_units(rem_svo).strip()
                                if rem_svo_txt:
                                    pred_clean = rem_svo_txt
                if (
                    utterance_topic_id is not None
                    and sentence_sub_attr
                    and not is_q
                    and any(unicodedata.numeric(ch, None) is not None for ch in pred_clean)
                    and sum(
                        1 for t in self._content_tokens_for_registry(pred_clean)
                        if not any(unicodedata.numeric(ch, None) is not None for ch in t)
                    ) == 0
                    and sentence_sub_attr.lower() not in pred_clean.lower()
                ):
                    pred_clean = f"{sentence_sub_attr} {pred_clean}".strip()
                stem, el_surf, pol = self.canonical_element_surface(pred_clean)
                inherited_ent_id = utterance_topic_id if utterance_topic_id is not None else (
                    prev_sent_topic_id
                    if (prev_sent_topic_id is not None and not sent_had_disc_shift)
                    else (
                        core.desk.active_entity_id
                        if (is_q and not sent_had_disc_shift and core is not None)
                        else None
                    )
                )
                is_neg_invite_tl = bool(
                    is_q
                    and wh_hit is None
                    and pol < 0
                    and neural_act == ACT_INVITE
                    and not (core is not None and inherited_ent_id is not None and core.ltm.is_a.get(inherited_ent_id))
                )
                if is_q:
                    if is_neg_invite_tl:
                        act = ACT_INVITE
                        q_pol = 0
                    else:
                        act = ACT_ASK_WH if wh_hit is not None else ACT_ASK_YN
                        q_pol = 0 if pol > 0 else -1
                else:
                    act = ACT_REVISE if neural_act == ACT_REVISE else ACT_ASSERT
                    q_pol = pol
                if act == ACT_ASK_WH and wh_hit and stem == wh_hit:
                    el_id = REL_IS_A
                    surf_out = ""
                else:
                    el_id = self._register_element_with_tokens(stem, el_surf, pol=q_pol, raw_pred=pred_clean)
                    surf_out = el_surf
                is_bare_q_topic_frame = bool(
                    split is None
                    and not is_q
                    and act == ACT_ASSERT
                    and q_pol > 0
                    and sent_idx in q_sent_indices
                    and not clause_raw.strip().endswith(("。", ".", "!", "！", "?", "？"))
                )
                omit_prop_start = len(props)
                props.append(Proposition(
                    speech_act=act,
                    entity_id=inherited_ent_id,
                    element_id=el_id,
                    polarity=q_pol,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                    surface_element=surf_out,
                    utterance_id=cur_utt_id,
                    is_topic_frame=is_bare_q_topic_frame,
                ))
                if el_id != REL_IS_A and not is_bare_q_topic_frame:
                    self._emit_relational_if_possible(
                        ent_id=inherited_ent_id,
                        pred_raw=pred_clean,
                        is_q=is_q,
                        neural_act=neural_act,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        clause_raw=clause_raw,
                        props=props,
                        allow_topic_fallback=False,
                        utterance_id=cur_utt_id,
                    )
                if extra_omit_ent_ids and inherited_ent_id is not None and not is_q:
                    # Also infer taxonomy link when coordinated subject clauses (`Both A and B ... C`) embed a known concept `C`
                    if act == ACT_ASSERT and q_pol > 0:
                        rhs_svo_items = segment_units_with_gaps(pred_clean, self.tokenizer, self.tree)
                        emb_cat_hit = self._known_concept_hit(rhs_svo_items, core=core) if rhs_svo_items else None
                        if emb_cat_hit is not None and emb_cat_hit[0] not in (inherited_ent_id, *extra_omit_ent_ids):
                            cat_svo_id = emb_cat_hit[0]
                            for target_ent_c in [inherited_ent_id, *extra_omit_ent_ids]:
                                props.append(Proposition(
                                    speech_act=ACT_ASSERT,
                                    entity_id=target_ent_c,
                                    element_id=REL_IS_A,
                                    polarity=1,
                                    target_entity_id=cat_svo_id,
                                    speaker_id=speaker_id,
                                    turn_id=turn_id,
                                    doc_id=doc_id,
                                    raw_text=clause_raw,
                                    utterance_id=cur_utt_id,
                                ))
                    base_emitted_omit = list(props[omit_prop_start:])
                    for ex_cid_o in extra_omit_ent_ids:
                        for bp_o in base_emitted_omit:
                            if bp_o.entity_id == inherited_ent_id and bp_o.element_id != REL_IS_A:
                                props.append(replace(bp_o, entity_id=ex_cid_o))
                continue

            assert split is not None
            if not is_q and split[0] > 0:
                _s_idx0, _, _s_items0 = split
                _l_clean0 = self._strip_clause_tails(self._strip_leading_determiners(_s_items0[:_s_idx0]))
                _l_surf0 = _canon_key(_join_gap_units(_l_clean0))
                if (
                    _l_surf0
                    and _l_surf0 not in self.registry.surface_to_concept
                    and _l_surf0 not in anaph_pron_set
                    and self._known_concept_hit(_l_clean0) is None
                ):
                    _r_its0 = list(_s_items0[_s_idx0 + 1:])
                    if _r_its0:
                        _r_its0[0] = (_r_its0[0][0], False)
                        _r_str0 = _join_gap_units(_r_its0)
                        _sub_sp0 = self._find_best_connector_units(_r_str0)
                        if _sub_sp0 is not None and _sub_sp0[0] > 0:
                            _sl_clean0 = self._strip_clause_tails(
                                self._strip_leading_determiners(_sub_sp0[2][:_sub_sp0[0]])
                            )
                            _sl_surf0 = _canon_key(_join_gap_units(_sl_clean0))
                            if (
                                _sl_surf0 in self.registry.surface_to_concept
                                or self._known_concept_hit(_sl_clean0) is not None
                            ):
                                split = _sub_sp0
                                split_from_rel = False
                                clean = _r_str0
                                clean_items = list(_sub_sp0[2])
            c_idx, _, items_seq = split

            # Question-initial connector (`Is an apple red?`, `Did you know octopuses have 3 hearts?`)
            if c_idx == 0:
                inv_tail = items_seq[1:]
                inv_neg_tok: tuple[str, bool] | None = None
                if inv_tail and inv_tail[0][0].lower() in {n.lower() for n in self.stats.neg_units if n}:
                    inv_neg_tok = (inv_tail[0][0], False)
                    inv_tail = list(inv_tail[1:])
                    if inv_tail:
                        inv_tail[0] = (inv_tail[0][0], False)
                trimmed_inv = self._strip_leading_determiners(inv_tail)
                ent_items, rest_items = self._split_entity_and_rest_in_inverted_q(inv_tail)
                if inv_neg_tok is not None:
                    rest_items = [inv_neg_tok] + ([(rest_items[0][0], True)] + list(rest_items[1:]) if rest_items else [])
                # Check if `rest_items` embeds a complete SVO complement clause (`Did you know [comp] octopuses have 3 hearts?`)
                if len(rest_items) >= 4 and (
                    _canon_key(_join_gap_units(ent_items)) in anaph_pron_set
                    or _canon_key(_join_gap_units(ent_items)) not in self.registry.surface_to_concept
                ):
                    sub_rest = list(rest_items[1:])
                    comp_linkers = {
                        r.lower()
                        for r in (self.stats.rel_connectors + self.stats.leading_determiners)
                        if r and r.lower() not in topic_set_low
                    }
                    if len(sub_rest) >= 4 and sub_rest[0][0].lower() in comp_linkers:
                        cand_after = list(sub_rest[1:])
                        cand_after[0] = (cand_after[0][0], False)
                        if self._find_best_connector_units(_join_gap_units(cand_after)) is not None:
                            sub_rest = cand_after
                    if sub_rest:
                        sub_rest[0] = (sub_rest[0][0], False)
                    sub_clause = _join_gap_units(sub_rest)
                    sub_wh = self._detect_wh(sub_clause)
                    sub_split = self._find_best_connector_units(sub_clause)
                    if sub_split is not None and sub_split[0] >= 1 and sub_wh is None:
                        emb_props = self.extract_propositions(
                            sub_clause + ".",
                            speaker_id=speaker_id,
                            turn_id=turn_id,
                            doc_id=doc_id,
                            core=core,
                        )
                        if emb_props:
                            props.extend(emb_props)
                            if emb_props[0].entity_id is not None:
                                utterance_topic_id = emb_props[0].entity_id
                            continue
                    if sub_wh is not None and self._known_concept_hit(sub_rest) is not None:
                        wh_pos = next(
                            (wi for wi, (wu, _) in enumerate(sub_rest) if wu.lower() == sub_wh.lower()),
                            None,
                        )
                        if wh_pos is not None and len(sub_rest) - wh_pos >= 3:
                            wh_sub = list(sub_rest[wh_pos:])
                            wh_sub[0] = (wh_sub[0][0], False)
                            wh_clause = _join_gap_units(wh_sub)
                            emb_q_props = self.extract_propositions(
                                wh_clause + "?",
                                speaker_id=speaker_id,
                                turn_id=turn_id,
                                doc_id=doc_id,
                                core=core,
                            )
                            if emb_q_props and any(ep.entity_id is not None for ep in emb_q_props):
                                props.extend(replace(ep, utterance_id=cur_utt_id) for ep in emb_q_props)
                                first_ent = next((ep.entity_id for ep in emb_q_props if ep.entity_id is not None), None)
                                if first_ent is not None:
                                    utterance_topic_id = first_ent
                                    if (
                                        sub_split is None
                                        and any(sub_wh.lower() in (ep.surface_element or "").lower() for ep in emb_q_props)
                                        and not any(ep.speech_act == ACT_ASK_YN for ep in emb_q_props)
                                    ):
                                        o_stem, o_surf, o_pol = self.canonical_element_surface(clean)
                                        o_el_id = self._register_element_with_tokens(o_stem, o_surf, pol=o_pol, raw_pred=clean)
                                        props.append(Proposition(
                                            speech_act=ACT_ASK_YN,
                                            entity_id=first_ent,
                                            element_id=o_el_id,
                                            polarity=0 if o_pol > 0 else o_pol,
                                            speaker_id=speaker_id,
                                            turn_id=turn_id,
                                            doc_id=doc_id,
                                            raw_text=clause_raw,
                                            surface_element=o_surf,
                                            utterance_id=cur_utt_id,
                                        ))
                                continue
                ent_surf = _canon_key(_join_gap_units(self._strip_clause_tails(ent_items)))
                ent_id: int | None = None
                if ent_surf in self.registry.surface_to_concept:
                    ent_id = self.registry.surface_to_concept[ent_surf]
                else:
                    inv_hit = self._known_concept_hit(trimmed_inv)
                    if inv_hit is not None and inv_hit[1] == 0:
                        ent_id, inv_s, inv_e = inv_hit
                        new_rest = list(trimmed_inv[:inv_s]) + list(trimmed_inv[inv_e:])
                        if new_rest:
                            new_rest[0] = (new_rest[0][0], False)
                            rest_items = new_rest
                    elif ent_surf and self._is_valid_concept_surface(ent_surf):
                        ent_id = self._get_or_create_concept(ent_surf)
                rest_surf = _join_gap_units(self._strip_leading_determiners(rest_items))
                if ent_id is not None:
                    utterance_topic_id = ent_id
                stem, el_surf, pol = self.canonical_element_surface(rest_surf)
                el_id = self._register_element_with_tokens(stem, el_surf, pol=pol, raw_pred=rest_surf)
                props.append(Proposition(
                    speech_act=ACT_ASK_YN,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=0 if pol > 0 else pol,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                    surface_element=el_surf,
                    utterance_id=cur_utt_id,
                ))
                self._emit_relational_if_possible(
                    ent_id=ent_id,
                    pred_raw=rest_surf,
                    is_q=True,
                    neural_act=neural_act,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    clause_raw=clause_raw,
                    props=props,
                    allow_topic_fallback=False,
                    utterance_id=cur_utt_id,
                )
                continue

            left_items = items_seq[:c_idx]
            right_items = list(items_seq[c_idx + 1:])
            if right_items:
                right_items[0] = (right_items[0][0], False)

            left_probe_surf = _canon_key(
                _join_gap_units(self._strip_clause_tails(self._strip_leading_determiners(left_items)))
            )
            left_last_low = left_items[-1][0].lower() if left_items else ""
            left_unknown_non_wh = (
                left_probe_surf not in self.registry.surface_to_concept
                and self._known_concept_hit(left_items) is None
                and self._detect_wh(left_probe_surf) is None
            )
            left_is_frame = left_unknown_non_wh and (
                left_probe_surf in anaph_pron_set
                or left_last_low in anaph_pron_set
                or any(lu.lower() in coord_strip_set for lu, _ in left_items)
                or not self._is_valid_concept_surface(left_probe_surf)
                or len(left_items) <= 2
            )
            if left_is_frame and len(right_items) >= 3:
                r_lead_hit = self._known_concept_hit(right_items)
                clause_subj_conns = topic_set_low | (
                    {r.lower() for r in self.stats.rel_connectors if len(r) >= 2} if not spaced else set()
                )
                has_r_subj_conn = (
                    r_lead_hit is not None
                    and r_lead_hit[1] == 0
                    and (
                        any(
                            right_items[k_rc][0].lower() in clause_subj_conns
                            for k_rc in range(r_lead_hit[2], min(len(right_items) - 1, r_lead_hit[2] + 4))
                        )
                        or (r_lead_hit[2] >= 2 and r_lead_hit[2] < len(right_items) and right_items[r_lead_hit[2] - 1][0].lower() in clause_subj_conns)
                    )
                )
                if has_r_subj_conn:
                    sub_r_clause = _join_gap_units(right_items) + ("?" if is_q else ".")
                    emb_r_props = self.extract_propositions(
                        sub_r_clause,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        lm=lm,
                        projector=projector,
                        vocab=vocab,
                        device=device,
                        core=core,
                    )
                    if emb_r_props:
                        for ep in emb_r_props:
                            ep.utterance_id = cur_utt_id
                        props.extend(emb_r_props)
                        if emb_r_props[0].entity_id is not None:
                            utterance_topic_id = emb_r_props[0].entity_id
                        prev_sent_topic_id = None
                        continue

            # In spaced SVO inverted questions where a medial auxiliary (`have`/`are`) won `c_idx > 0`:
            # - `do octopuses` (aux + subj) -> strip leading aux `do`
            # - `did you know [that] octopuses` (aux + pron + matrix_verb + [comp +] subj) -> extract `octopuses` as embedded factive assertion
            svo_factive_assert = False
            if is_q and spaced and left_items and left_items[0][0].lower() in topic_set_low:
                left_wh_inv = self._detect_wh(_join_gap_units(left_items))
                if left_wh_inv is not None:
                    wh_i_inv = next(
                        (
                            wi
                            for wi, (wu, _) in enumerate(left_items)
                            if wu.lower() == left_wh_inv.lower()
                            or (
                                wi + 1 < len(left_items)
                                and not left_items[wi + 1][1]
                                and (wu + left_items[wi + 1][0]).lower() == left_wh_inv.lower()
                            )
                        ),
                        None,
                    )
                    if wh_i_inv is not None and wh_i_inv > 0 and len(items_seq) - wh_i_inv < len(items_seq):
                        wh_tail = list(items_seq[wh_i_inv:])
                        wh_tail[0] = (wh_tail[0][0], False)
                        emb_wh_props = self.extract_propositions(
                            _join_gap_units(wh_tail) + "?",
                            speaker_id=speaker_id,
                            turn_id=turn_id,
                            doc_id=doc_id,
                            lm=lm,
                            projector=projector,
                            vocab=vocab,
                            device=device,
                            core=core,
                        )
                        if emb_wh_props:
                            for ep in emb_wh_props:
                                ep.utterance_id = cur_utt_id
                            props.extend(emb_wh_props)
                            first_ent = next((ep.entity_id for ep in emb_wh_props if ep.entity_id is not None), None)
                            if first_ent is not None:
                                utterance_topic_id = first_ent
                            continue
                l_words = [u for u, _ in left_items if _is_word_unit(u)]
                if len(l_words) == 2 and left_wh_inv is None:
                    left_items = list(left_items[1:])
                    left_items[0] = (left_items[0][0], False)
                elif len(l_words) >= 3 and left_wh_inv is None:
                    left_items = [(l_words[-1], False)]
                    svo_factive_assert = True

            # In fallback rel_connector splits without an explicit topic connector (`タコって8本の腕があって`),
            # peel an earlier non-adnominal connector inside `left_items` if `left_items` is NOT a known concept.
            if split_from_rel and not spaced and len(left_items) >= 2:
                full_left_ck = _canon_key(_join_gap_units(self._strip_clause_tails(self._strip_leading_determiners(left_items))))
                if full_left_ck not in self.registry.surface_to_concept:
                    conn_c_str = items_seq[c_idx][0]
                    if len(conn_c_str) == 1:
                        non_adnom_conns = topic_set_low | {r.lower() for r in self.stats.rel_connectors if len(r) >= 2}
                    else:
                        non_adnom_conns = topic_set_low | {r.lower() for r in self.stats.rel_connectors if r}
                    if isinstance(self.tokenizer, MinimalSubstitutionTokenizer):
                        split_l: list[tuple[str, bool]] = []
                        two_char_conns = [c for c in non_adnom_conns if len(c) >= 2]
                        for l_i, (lu, lsp) in enumerate(left_items):
                            peel_l = False
                            if l_i > 0 and lu.lower() not in non_adnom_conns:
                                for tc in two_char_conns:
                                    if lu.lower().startswith(tc) and (
                                        len(lu) > len(tc) + 1 or (len(lu) > len(tc) and not lu[len(tc):].isascii())
                                    ):
                                        split_l.append((tc, lsp))
                                        split_l.extend(segment_units_with_gaps(lu[len(tc):], self.tokenizer, self.tree))
                                        peel_l = True
                                        break
                            if not peel_l:
                                split_l.append((lu, lsp))
                        left_items = split_l
                    for k_l in range(1, len(left_items) - 1):
                        if left_items[k_l][0].lower() in non_adnom_conns:
                            moved = list(left_items[k_l + 1:]) + [items_seq[c_idx]]
                            right_items = moved + right_items
                            left_items = list(left_items[:k_l])
                            break

            extra_coord_sub_items: list[list[tuple[str, bool]]] = []
            if not is_q and left_items:
                coord_subs = self._split_coordinated_subject_items(left_items)
                if coord_subs is not None and len(coord_subs) >= 2:
                    left_items = coord_subs[0]
                    extra_coord_sub_items = coord_subs[1:]

            left_raw = _join_gap_units(left_items)
            right_raw = _join_gap_units(right_items)

            # Neural social gate for everyday conversational turns with NO known memory/desk entities
            if neural_act in (ACT_SOCIAL, ACT_INVITE) and not self._any_known_match(left_raw, core):
                ent_probe = _join_gap_units(self._strip_clause_tails(self._strip_leading_determiners(left_items)))
                el_probe, _ = self.canonical_element_stem(right_raw)
                if not self._any_known_match(ent_probe, core) and _canon_key(el_probe) not in self.registry.surface_to_element:
                    props.append(Proposition(
                        neural_act, speaker_id=speaker_id, turn_id=turn_id, doc_id=doc_id,
                        raw_text=clause_raw, utterance_id=cur_utt_id,
                    ))
                    continue

            left_wh = self._detect_wh(left_raw)
            right_wh = self._detect_wh(right_raw)

            if is_q and left_wh is not None and left_wh in left_raw.lower():
                r_clean = self._strip_leading_determiners(self._strip_clause_tails(right_items))
                r_surf = _canon_key(_join_gap_units(r_clean))
                wh_q_pol = 0
                if r_surf in self.registry.surface_to_concept:
                    ent_id = self._get_or_create_concept(r_surf)
                    el_id = REL_IS_A
                    el_surf = ""
                    utterance_topic_id = ent_id
                else:
                    r_hit = self._known_concept_hit(r_clean, core=core)
                    left_rem_raw = _norm_surface(left_raw.lower().replace(left_wh, " " if spaced else ""))
                    left_rem_items = self._strip_leading_determiners(
                        self._strip_clause_tails(segment_units_with_gaps(left_rem_raw, self.tokenizer, self.tree))
                    ) if left_rem_raw else []
                    left_rem_surf = _canon_key(_join_gap_units(left_rem_items))
                    if r_hit is not None:
                        ent_id, r_s, r_e = r_hit
                        utterance_topic_id = ent_id
                        left_rem = _canon_key(left_raw.lower().replace(left_wh, " "))
                        rem_r_items = list(r_clean[:r_s]) + list(r_clean[r_e:])
                        if rem_r_items:
                            rem_r_items[0] = (rem_r_items[0][0], False)
                        right_rem = _join_gap_units(rem_r_items)
                        wh_pred = f"{left_rem} {right_rem}".strip()
                        if self._content_tokens_for_registry(wh_pred):
                            el_stem, el_surf, wh_p = self.canonical_element_surface(wh_pred)
                            wh_q_pol = 0 if wh_p > 0 else wh_p
                            el_id = self._register_element_with_tokens(el_stem, el_surf, pol=wh_p, raw_pred=wh_pred)
                        else:
                            el_id = REL_IS_A
                            el_surf = ""
                    else:
                        bridged_ent_id: int | None = None
                        if (
                            left_rem_surf not in self.registry.surface_to_concept
                            and self._known_concept_hit(left_rem_items) is None
                            and core is not None
                        ):
                            anchor_cid_w = utterance_topic_id if utterance_topic_id is not None else (
                                prev_sent_topic_id if prev_sent_topic_id is not None else core.desk.active_entity_id
                            )
                            if anchor_cid_w is not None:
                                r_toks_w = self._content_tokens_for_registry(r_surf)
                                if r_toks_w:
                                    anchor_toks_w: set[str] = set()
                                    for ec in core.ltm.entity_elements.get(anchor_cid_w, ()):
                                        if ec < 0:
                                            continue
                                        act_ec = [c for c in core.ltm.active_claims(anchor_cid_w, ec) if c.polarity != 0]
                                        if act_ec:
                                            anchor_toks_w.update(self.registry.element_tokens.get(ec, ()))
                                            for c_ec in act_ec:
                                                if c_ec.target_entity_id is not None:
                                                    tnm = self.registry.concept_name(c_ec.target_entity_id)
                                                    if tnm and tnm != "?":
                                                        anchor_toks_w.update(self._content_tokens_for_registry(tnm))
                                    if anchor_toks_w and any(
                                        core.ltm._token_match_pair(rt, at) for rt in r_toks_w for at in anchor_toks_w
                                    ):
                                        bridged_ent_id = anchor_cid_w
                        if bridged_ent_id is not None:
                            ent_id = bridged_ent_id
                            utterance_topic_id = ent_id
                            wh_pred = f"{left_rem_surf} {r_surf}".strip()
                            el_stem, el_surf, wh_p = self.canonical_element_surface(wh_pred)
                            wh_q_pol = 0 if wh_p > 0 else wh_p
                            el_id = self._register_element_with_tokens(el_stem, el_surf, pol=wh_p, raw_pred=wh_pred)
                        elif left_rem_surf and (
                            left_rem_surf in self.registry.surface_to_concept
                            or self._known_concept_hit(left_rem_items) is not None
                            or self._is_valid_concept_surface(left_rem_surf)
                        ):
                            l_hit = self._known_concept_hit(left_rem_items)
                            if left_rem_surf in self.registry.surface_to_concept:
                                ent_id = self.registry.surface_to_concept[left_rem_surf]
                            elif l_hit is not None:
                                ent_id = l_hit[0]
                            else:
                                ent_id = self._get_or_create_concept(left_rem_surf)
                            utterance_topic_id = ent_id
                            el_stem, el_surf, wh_p = self.canonical_element_surface(right_raw)
                            wh_q_pol = 0 if wh_p > 0 else wh_p
                            el_id = self._register_element_with_tokens(el_stem, el_surf, pol=wh_p, raw_pred=right_raw)
                        else:
                            el_stem, el_surf, wh_p = self.canonical_element_surface(right_raw)
                            wh_q_pol = 0 if wh_p > 0 else wh_p
                            ent_id = None
                            el_id = self._register_element_with_tokens(el_stem, el_surf, pol=wh_p, raw_pred=right_raw)
                props.append(Proposition(
                    speech_act=ACT_ASK_WH,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=wh_q_pol,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                    surface_element=el_surf,
                    utterance_id=cur_utt_id,
                ))
                if split_from_rel and ent_id is not None:
                    o_stem, o_surf, _ = self.canonical_element_surface(right_raw)
                    o_eid = self._register_element_with_tokens(o_stem, o_surf, pol=1, raw_pred=right_raw)
                    props.append(Proposition(
                        speech_act=ACT_ASK_YN,
                        entity_id=ent_id,
                        element_id=o_eid,
                        polarity=0,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        raw_text=clause_raw,
                        surface_element=o_surf,
                        utterance_id=cur_utt_id,
                    ))
                continue

            ent_clean_items = self._strip_clause_tails(self._strip_leading_determiners(left_items))
            ent_surface = _canon_key(_join_gap_units(ent_clean_items))
            ent_words_low = [w.lower() for w in ent_surface.split()] if spaced else [ent_surface]
            if ent_surface in anaph_pron_set or (len(ent_words_low) == 2 and ent_words_low[-1] in anaph_pron_set):
                ant_cid = utterance_topic_id if utterance_topic_id is not None else (
                    prev_sent_topic_id if prev_sent_topic_id is not None else (
                        core.desk.active_entity_id if core is not None else None
                    )
                )
                if ant_cid is not None:
                    ant_nm = self.registry.concept_name(ant_cid)
                    if ant_nm and ant_nm != "?":
                        ent_surface = _canon_key(ant_nm)
            embedded_hit = None
            if ent_surface and ent_surface not in self.registry.surface_to_concept:
                embedded_hit = self._known_concept_hit(ent_clean_items)
            if (
                ent_surface
                and ent_surface not in self.registry.surface_to_concept
                and len(ent_clean_items) >= 2
                and (embedded_hit is None or embedded_hit[1] > 0)
            ):
                has_ent_gaps = any(sp for _, sp in ent_clean_items)
                for k_suf in range(1, len(ent_clean_items)):
                    if has_ent_gaps and not ent_clean_items[k_suf][1]:
                        continue
                    cand_ent = _canon_key(_join_gap_units(ent_clean_items[k_suf:]))
                    if cand_ent and cand_ent in self.registry.surface_to_concept:
                        ent_surface = cand_ent
                        embedded_hit = None
                        break
            if not ent_surface:
                continue

            # Anaphoric attribute-bridging: unknown or target-only subject NP (`心臓`) sharing content tokens with `anchor_cid`'s active LTM claims
            existing_cid = self.registry.surface_to_concept.get(ent_surface)
            has_own_subject_claims = (
                existing_cid is not None
                and core is not None
                and any(
                    core.ltm.active_claims(existing_cid, ec)
                    for ec in core.ltm.entity_elements.get(existing_cid, ())
                    if ec >= 0
                )
            )
            if embedded_hit is None and not has_own_subject_claims and core is not None:
                anchor_cid = utterance_topic_id if utterance_topic_id is not None else (
                    prev_sent_topic_id if prev_sent_topic_id is not None else core.desk.active_entity_id
                )
                if anchor_cid is not None and anchor_cid != existing_cid:
                    lhs_toks = self._content_tokens_for_registry(ent_surface)
                    if lhs_toks:
                        anchor_toks: set[str] = set()
                        for ec in core.ltm.entity_elements.get(anchor_cid, ()):
                            if ec < 0:
                                continue
                            act_ec = [c for c in core.ltm.active_claims(anchor_cid, ec) if c.polarity != 0]
                            if act_ec:
                                anchor_toks.update(self.registry.element_tokens.get(ec, ()))
                                for c_ec in act_ec:
                                    if c_ec.target_entity_id is not None:
                                        tnm = self.registry.concept_name(c_ec.target_entity_id)
                                        if tnm and tnm != "?":
                                            anchor_toks.update(self._content_tokens_for_registry(tnm))
                        if anchor_toks and all(
                            any(core.ltm._token_match_pair(lt, at) for at in anchor_toks)
                            for lt in lhs_toks
                        ):
                            embedded_hit = (anchor_cid, 0, 0)

            # Embedded known-entity anchoring for compound/possessive subject NPs (`タコの心臓のうち2つ` -> anchor `タコ`)
            if embedded_hit is not None:
                known_cid, _, known_end = embedded_hit
                utterance_topic_id = known_cid
                tail_items = list(ent_clean_items[known_end:])
                if tail_items and tail_items[0][0].lower() in conn_all_set:
                    tail_items = tail_items[1:]
                tail_str = _join_gap_units(tail_items).strip()
                if tail_str and not any(unicodedata.numeric(ch, None) is not None for ch in tail_str):
                    sentence_sub_attr = tail_str
                joiner = " " if (tail_str and right_raw and (_has_latin_or_spaced_words(tail_str) or _has_latin_or_spaced_words(right_raw))) else ""
                if split_from_rel:
                    rel_mid = items_seq[c_idx][0]
                elif (not spaced) and tail_str and right_raw:
                    rel_mid = " "
                else:
                    rel_mid = joiner
                comp_pred = f"{tail_str}{rel_mid}{right_raw}".strip() if tail_str else right_raw
                c_wh = self._detect_wh(comp_pred)
                if is_q and c_wh is not None:
                    rem_c = _canon_key(comp_pred.lower().replace(c_wh, " "))
                    rem_u_c = self._strip_clause_tails(segment_units_with_gaps(rem_c, self.tokenizer, self.tree))
                    rem_stem_c = _canon_key(_join_gap_units(rem_u_c))
                    c_el_id = REL_IS_A if len(rem_stem_c) < 1 else self._register_element_with_tokens(
                        rem_stem_c, rem_stem_c, pol=1, raw_pred=rem_stem_c
                    )
                    props.append(Proposition(
                        speech_act=ACT_ASK_WH,
                        entity_id=known_cid,
                        element_id=c_el_id,
                        polarity=0,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        raw_text=clause_raw,
                        surface_element=rem_stem_c if c_el_id != REL_IS_A else "",
                        utterance_id=cur_utt_id,
                    ))
                else:
                    comp_items = segment_units_with_gaps(comp_pred, self.tokenizer, self.tree)
                    known_in_ltm = bool(core is not None and core.ltm.entity_elements.get(known_cid))
                    comp_pred, comp_factive = self._unwrap_quotative_epistemic_rhs(
                        comp_items, comp_pred, is_q=is_q, spaced=spaced, ent_in_ltm=known_in_ltm
                    )
                    c_stem, c_surf, c_pol = self.canonical_element_surface(comp_pred)
                    c_el_id = self._register_element_with_tokens(c_stem, c_surf, pol=c_pol, raw_pred=comp_pred)
                    c_eff_q = is_q and not comp_factive
                    c_act = ACT_ASK_YN if c_eff_q else (ACT_REVISE if neural_act == ACT_REVISE else ACT_ASSERT)
                    c_is_topic_frame = bool(
                        (not c_eff_q)
                        and (not right_raw.strip() or _canon_key(right_raw) in conn_all_set)
                        and c_act == ACT_ASSERT
                        and c_pol > 0
                        and sent_idx in q_sent_indices
                        and not clause_raw.strip().endswith(("。", ".", "!", "！", "?", "？"))
                    )
                    props.append(Proposition(
                        speech_act=c_act,
                        entity_id=known_cid,
                        element_id=c_el_id,
                        polarity=0 if (c_eff_q and c_pol > 0) else c_pol,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        raw_text=clause_raw,
                        surface_element=c_surf,
                        utterance_id=cur_utt_id,
                        is_topic_frame=c_is_topic_frame,
                    ))
                    if not c_is_topic_frame:
                        self._emit_relational_if_possible(
                            ent_id=known_cid,
                            pred_raw=comp_pred,
                            is_q=c_eff_q,
                            neural_act=neural_act,
                            speaker_id=speaker_id,
                            turn_id=turn_id,
                            doc_id=doc_id,
                            clause_raw=clause_raw,
                            props=props,
                            allow_topic_fallback=True,
                            utterance_id=cur_utt_id,
                        )
                continue

            had_sent_topic_before = utterance_topic_id is not None
            if self._is_valid_concept_surface(ent_surface):
                ent_id = self._get_or_create_concept(ent_surface)
                utterance_topic_id = ent_id
            else:
                ent_id = None

            if is_q and right_wh is not None:
                rem = _canon_key(right_raw.lower().replace(right_wh, " "))
                rem_u = self._strip_clause_tails(segment_units_with_gaps(rem, self.tokenizer, self.tree))
                rem_stem = _canon_key(_join_gap_units(rem_u))
                el_id = REL_IS_A if len(rem_stem) < 1 else self._register_element_with_tokens(
                    rem_stem, rem_stem, pol=1, raw_pred=rem_stem
                )
                props.append(Proposition(
                    speech_act=ACT_ASK_WH,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=0,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                    surface_element=rem_stem if el_id != REL_IS_A else "",
                    utterance_id=cur_utt_id,
                ))
                continue

            ent_in_ltm = bool(core is not None and ent_id is not None and core.ltm.entity_elements.get(ent_id))
            right_raw, factive_embedded_assert = self._unwrap_quotative_epistemic_rhs(
                right_items, right_raw, is_q=is_q, spaced=spaced, ent_in_ltm=ent_in_ltm
            )
            factive_embedded_assert = factive_embedded_assert or svo_factive_assert
            is_eff_q = is_q and not factive_embedded_assert

            rhs_segments = [right_raw]
            if not is_eff_q:
                if not spaced:
                    r_low = right_raw.lower()
                    neg_cands = sorted({n.lower() for n in self.stats.neg_units if len(n) >= 2}, key=len, reverse=True)
                    converb_infs = [i.lower() for i in self.stats.inflection_suffixes if 1 <= len(i) <= 2 and not i.isascii()]
                    neg_base_low = self.stats.neg_base.lower() if self.stats.neg_base else ""
                    split_pos: int | None = None
                    for nu_m in neg_cands:
                        cand_pats = [nu_m + inf_m for inf_m in converb_infs]
                        if len(nu_m) >= 2 and neg_base_low and not nu_m.endswith(neg_base_low):
                            cand_pats.append(nu_m)
                        for pat_m in cand_pats:
                            idx_m = r_low.find(pat_m)
                            if idx_m >= 1 and (len(r_low) - (idx_m + len(pat_m))) >= 2:
                                split_pos = idx_m + len(pat_m)
                                break
                        if split_pos is not None:
                            break
                    if split_pos is not None:
                        rhs_segments = [right_raw[:split_pos], right_raw[split_pos:]]
                elif clause_conj_set:
                    for r_k in range(1, len(right_items) - 1):
                        if right_items[r_k][0].lower() in clause_conj_set:
                            seg_a = _join_gap_units(right_items[:r_k])
                            seg_b_its = list(right_items[r_k + 1:])
                            seg_b_its[0] = (seg_b_its[0][0], False)
                            seg_b = _join_gap_units(seg_b_its)
                            if seg_a and seg_b:
                                rhs_segments = [seg_a, seg_b]
                                break

            main_prop_start = len(props)
            for seg_rhs in rhs_segments:
                seg_items = segment_units_with_gaps(seg_rhs, self.tokenizer, self.tree) or right_items
                stem, el_surf, pol = self.canonical_element_surface(seg_rhs)
                right_noun_items = self._strip_clause_tails(self._strip_leading_determiners(seg_items))
                if not spaced and len(right_noun_items) >= 2 and right_noun_items[-1][0].lower() in {
                    r.lower() for r in self.stats.rel_connectors if len(r) == 1 and not r.isascii()
                }:
                    right_noun_items = right_noun_items[:-1]
                raw_right_noun = _canon_key(_join_gap_units(right_noun_items))
                el_id = self._register_element_with_tokens(stem, el_surf, pol=pol, raw_pred=seg_rhs)
                is_neg_invite_main = bool(
                    is_eff_q
                    and wh_hit is None
                    and pol < 0
                    and neural_act == ACT_INVITE
                    and not (core is not None and ent_id is not None and core.ltm.is_a.get(ent_id))
                )
                if is_neg_invite_main:
                    act = ACT_INVITE
                else:
                    act = ACT_ASK_YN if is_eff_q else ACT_ASSERT
                    if not is_eff_q and neural_act == ACT_REVISE:
                        act = ACT_REVISE

                props.append(Proposition(
                    speech_act=act,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=0 if (is_neg_invite_main or (is_eff_q and pol > 0)) else pol,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    raw_text=clause_raw,
                    surface_element=el_surf,
                    utterance_id=cur_utt_id,
                ))
                if (
                    doc_id == "chat"
                    and act == ACT_ASSERT
                    and existing_cid is None
                    and not had_sent_topic_before
                    and ent_id is not None
                    and not any(unicodedata.numeric(ch, None) is not None for ch in ent_surface)
                    and core is not None
                    and core.desk.active_entity_id is not None
                    and core.desk.active_entity_id != ent_id
                    and sent_idx == 0
                    and not clause_had_disc_shift
                ):
                    act_ent_id = core.desk.active_entity_id
                    rhs_cid_chk = self.registry.surface_to_concept.get(raw_right_noun) if raw_right_noun else None
                    is_known_tax_super = bool(
                        rhs_cid_chk is not None
                        and any(rhs_cid_chk in parents for parents in core.ltm.is_a.values())
                    )
                    act_already_has_el = bool(core.ltm.belief_state(act_ent_id, el_id)[0] != 0)
                    ent_starts_anaph = bool(
                        ent_surface
                        and (
                            ent_surface.lower() in anaph_pron_set
                            or (spaced and ent_surface.split()[0].lower() in anaph_pron_set)
                        )
                    )
                    rhs_has_digit = any(unicodedata.numeric(ch, None) is not None for ch in seg_rhs)
                    skip_sibling_tax_bridge = (
                        (is_known_tax_super or act_already_has_el)
                        and (not ent_starts_anaph)
                        and (not rhs_has_digit)
                    )
                    if not skip_sibling_tax_bridge:
                        br_raw = f"{ent_surface} {seg_rhs}".strip()
                        br_stem, br_surf, br_pol = self.canonical_element_surface(br_raw)
                        br_el_id = self._register_element_with_tokens(br_stem, br_surf, pol=br_pol, raw_pred=br_raw)
                        props.append(Proposition(
                            speech_act=ACT_ASSERT,
                            entity_id=act_ent_id,
                            element_id=br_el_id,
                            polarity=br_pol,
                            speaker_id=speaker_id,
                            turn_id=turn_id,
                            doc_id=doc_id,
                            raw_text=clause_raw,
                            surface_element=br_surf,
                            utterance_id=cur_utt_id,
                        ))
                        utterance_topic_id = act_ent_id
                # Also emit relational target split alongside full unary proposition so both direct and content lookups succeed
                self._emit_relational_if_possible(
                    ent_id=ent_id,
                    pred_raw=seg_rhs,
                    is_q=is_eff_q,
                    neural_act=neural_act,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    doc_id=doc_id,
                    clause_raw=clause_raw,
                    props=props,
                    allow_topic_fallback=True,
                    utterance_id=cur_utt_id,
                )
                if (
                    ent_id is not None
                    and act == ACT_ASSERT
                    and pol > 0
                    and raw_right_noun
                    and raw_right_noun != ent_surface
                    and self._is_valid_concept_surface(raw_right_noun)
                ):
                    cat_id = self._get_or_create_concept(raw_right_noun)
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
                        utterance_id=cur_utt_id,
                    ))
                    if raw_right_noun not in self.registry.surface_to_concept or right_noun_items:
                        emb_cat = self._known_concept_hit(right_noun_items, core=core)
                        if emb_cat is not None and emb_cat[0] not in (ent_id, cat_id):
                            props.append(Proposition(
                                speech_act=ACT_ASSERT,
                                entity_id=ent_id,
                                element_id=REL_IS_A,
                                polarity=1,
                                target_entity_id=emb_cat[0],
                                speaker_id=speaker_id,
                                turn_id=turn_id,
                                doc_id=doc_id,
                                raw_text=clause_raw,
                                utterance_id=cur_utt_id,
                            ))
                elif (
                    ent_id is not None
                    and act == ACT_ASSERT
                    and pol < 0
                    and el_surf
                    and _canon_key(el_surf) != ent_surface
                ):
                    el_surf_ck = _canon_key(el_surf)
                    neg_cat_id = self.registry.surface_to_concept.get(el_surf_ck)
                    if neg_cat_id is None:
                        neg_cat_items = segment_units_with_gaps(el_surf_ck, self.tokenizer, self.tree)
                        emb_neg_cat = self._known_concept_hit(neg_cat_items, core=core) if neg_cat_items else None
                        if emb_neg_cat is not None and emb_neg_cat[1] == 0:
                            neg_cat_id = emb_neg_cat[0]
                    if neg_cat_id is not None and neg_cat_id != ent_id:
                        props.append(Proposition(
                            speech_act=ACT_ASSERT,
                            entity_id=ent_id,
                            element_id=REL_IS_A,
                            polarity=-1,
                            target_entity_id=neg_cat_id,
                            speaker_id=speaker_id,
                            turn_id=turn_id,
                            doc_id=doc_id,
                            raw_text=clause_raw,
                            utterance_id=cur_utt_id,
                        ))
                elif (
                    ent_id is not None
                    and act == ACT_ASK_YN
                    and raw_right_noun
                    and raw_right_noun != ent_surface
                    and raw_right_noun in self.registry.surface_to_concept
                ):
                    cat_q_id = self.registry.surface_to_concept[raw_right_noun]
                    props.append(Proposition(
                        speech_act=ACT_ASK_YN,
                        entity_id=ent_id,
                        element_id=REL_IS_A,
                        polarity=0 if pol > 0 else pol,
                        target_entity_id=cat_q_id,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        raw_text=clause_raw,
                        utterance_id=cur_utt_id,
                    ))
            if extra_coord_sub_items and ent_id is not None:
                base_clause_props = list(props[main_prop_start:])
                for ex_items in extra_coord_sub_items:
                    ex_clean = self._strip_clause_tails(self._strip_leading_determiners(ex_items))
                    ex_surf = _canon_key(_join_gap_units(ex_clean))
                    if ex_surf and self._is_valid_concept_surface(ex_surf):
                        ex_id = self._get_or_create_concept(ex_surf)
                        for bp in base_clause_props:
                            if bp.entity_id == ent_id:
                                props.append(replace(bp, entity_id=ex_id))
                        utterance_topic_id = ex_id
        if _prev_meta_si >= 0:
            for _p_m in props[_prev_prop_start:]:
                _p_m.sent_idx = _prev_meta_si
                if _prev_meta_sh and _p_m.entity_id is None:
                    _p_m.block_zero_anaphora = True
        max_disc_shift_si = max(disc_shift_sents) if disc_shift_sents else -1
        explicit_ent_sents = [_p_e.sent_idx for _p_e in props if _p_e.sent_idx >= 0 and _p_e.entity_id is not None]
        max_explicit_ent_si = max(explicit_ent_sents) if explicit_ent_sents else -1
        for _p_za in props:
            if _p_za.entity_id is None and _p_za.speech_act == ACT_ASSERT:
                if _p_za.sent_idx >= 0 and (_p_za.sent_idx < max_disc_shift_si or _p_za.sent_idx < max_explicit_ent_si):
                    _p_za.block_zero_anaphora = True
                elif (
                    _p_za.element_id is not None
                    and _p_za.element_id >= 0
                    and not self.registry.element_tokens.get(_p_za.element_id, ())
                ):
                    _p_za.block_zero_anaphora = True
        return props


class UnifiedProtoMindChat:
    """End-to-end free-form multilingual conversation + ThoughtBox reasoning + silent reading wrapper."""

    def __init__(
        self,
        vocab: AnySubwordTokenizer | CharVocab,
        lm: ProtoMindLM,
        embedder: ThoughtBoxEmbedder,
        projector: WorkspaceProjector,
        core: ProtoMindCore,
        tree: GrowingUnitTree,
        lang_stats: UnsupervisedLanguageStats,
        device: torch.device | None = None,
        metacog: MetacognitiveController | None = None,
        neural_extractor: NeuralWorkspaceExtractor | None = None,
        concept_jepa: ConceptJEPA | None = None,
        extractor_mode: str = "auto",
    ) -> None:
        self.vocab = vocab
        self.lm = lm
        self.embedder = embedder
        self.projector = projector
        self.lm.eval()
        self.embedder.eval()
        self.projector.eval()
        self.core = core
        self.tree = tree
        self.lang_stats = lang_stats
        # MinimalSubstitutionTokenizer cuts cleanly at boundaries & paradigms; fixed BPE uses gap-preserving tree cuts
        tok_for_ext = vocab if isinstance(vocab, MinimalSubstitutionTokenizer) else None
        self.extractor = WorkspaceExtractor(lang_stats, tree, core.registry, tokenizer=tok_for_ext)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metacog = (
            metacog.to(self.device)
            if metacog is not None
            else MetacognitiveController(d_model=lm.d_model, calibrated_init=False).to(self.device)
        )
        self.metacog.eval()
        self.core.knowledge.metacog = getattr(self, "metacog", None)
        self.epistemic_gate_path: Path | None = None
        self.neural_extractor = neural_extractor.to(self.device).eval() if neural_extractor is not None else None
        self.reading_extractor = None  # learned memory-entrance extractor (attach_reading_extractor)
        self.speech_realizer = None
        self.epistemic_calibrator = None
        self._v4_fallback_sents = 0
        self._v4_total_sents = 0
        self.concept_jepa = concept_jepa.to(self.device).eval() if concept_jepa is not None else None
        self._extractor_mode: str = "statistical"
        self.extractor_mode = extractor_mode
        self.history_turns: list[tuple[int, str]] = []
        self.turn_seq = 0
        self._last_turn_emitted_entity_id: int | None = None
        self._last_assistant_inquiry_text: str = ""
        self.last_copy_ids_count = 0
        self.last_copy_gate_mean: float | None = None
        self._long_tok_ids: set[int] = (
            {i for i, b in enumerate(vocab.token_bytes) if i >= vocab.n_special and len(b) >= 4}
            if _is_subword_tokenizer(vocab)
            else set()
        )
        self._ws_tok_ids: set[int] = (
            {
                i
                for i, b in enumerate(vocab.token_bytes)
                if i >= vocab.n_special and b and b != b"\n" and b.strip() == b""
            }
            if _is_subword_tokenizer(vocab)
            else ({vocab.stoi[s] for s in vocab.itos if s and s != "\n" and s.isspace()} if hasattr(vocab, "itos") else set())
        )

    def observe_novel_units(self, text: str, *, min_count: int = 1) -> list[dict]:
        """Dynamically sprout unseen spans in `MinimalSubstitutionTokenizer` and expand `ProtoMindLM` compositionally."""
        if not isinstance(self.vocab, MinimalSubstitutionTokenizer):
            return []
        sprouted = self.vocab.observe_and_sprout(text, min_count=min_count)
        if not sprouted:
            return []
        specs = [(item["constituent_ids"], item["neighbor_ids"]) for item in sprouted]
        self.lm.grow_vocab_compositional(specs)
        for item in sprouted:
            uid = int(item["token_id"])
            if 0 <= uid < len(self.vocab.token_bytes) and len(self.vocab.token_bytes[uid]) >= 4:
                self._long_tok_ids.add(uid)
        return sprouted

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
    def _encode_slot_vecs(
        self,
        surface_hint: str,
        ent_str: str,
        el_str: str,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        concept_vec = None
        if surface_hint:
            h_ids = self.vocab.encode(surface_hint)[:self.lm.ctx]
            if h_ids:
                hx = torch.tensor([h_ids], dtype=torch.long, device=self.device)
                h = self.lm.encode_hidden(hx)
                concept_vec = self.projector.forward(h)["concept_vec"]

        entity_vec = None
        has_entity = None
        if ent_str:
            e_ids = self.vocab.encode(ent_str)[:24]
            if e_ids:
                ex = torch.tensor([e_ids], dtype=torch.long, device=self.device)
                em = torch.ones_like(ex, dtype=torch.bool)
                if getattr(self.embedder, "token_slots", False):
                    entity_vec, has_entity = self.lm.slot_token_embeddings(ex, em, max_slots=self.embedder.n_ent_slots)
                else:
                    entity_vec, _ = self.lm.pool_slot_embeddings(ex, em)

        element_vec = None
        has_element = None
        if el_str:
            l_ids = self.vocab.encode(el_str)[:24]
            if l_ids:
                lx = torch.tensor([l_ids], dtype=torch.long, device=self.device)
                lm_m = torch.ones_like(lx, dtype=torch.bool)
                if getattr(self.embedder, "token_slots", False):
                    element_vec, has_element = self.lm.slot_token_embeddings(lx, lm_m, max_slots=self.embedder.n_el_slots)
                else:
                    element_vec, _ = self.lm.pool_slot_embeddings(lx, lm_m)

        return concept_vec, entity_vec, has_entity, element_vec, has_element

    @torch.no_grad()
    def _thought_prefix_from_tbs(self, tbs: list[ThoughtBox], surface_hint: str = "") -> torch.Tensor:
        """Compute prefix tokens from active WorkingDesk items (constant `[Empty Desk]` when empty in desk_mode)."""
        if not getattr(self.embedder, "desk_mode", False):
            tb = tbs[-1] if tbs else ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0)
            return self._thought_prefix(tb, surface_hint=surface_hint)

        active = [t for t in tbs if t.has_desk_evidence()]
        if not active:
            return self.embedder(
                torch.tensor([DESK_EMPTY], dtype=torch.long, device=self.device),
                torch.tensor([ACT_SOCIAL], dtype=torch.long, device=self.device),
                torch.tensor([1], dtype=torch.long, device=self.device),
                concept_vec=None,
                entity_vec=None,
                element_vec=None,
                unk_kind_ids=torch.tensor([UNKNOWN_NONE], dtype=torch.long, device=self.device),
                has_entity=None,
                has_element=None,
            )

        tb = active[-1]
        desk_sig, pol_idx, unk_id = tb.to_desk_tuple()
        ent_str, el_str = _resolve_thought_slot_strings(tb, self.core.registry)
        if len(active) >= 2 and tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED):
            multi_els: list[str] = []
            seen_mel: set[str] = set()
            for t_act in active:
                if t_act.epistemic_state in (STATE_KNOWN, STATE_DERIVED) and t_act.entity_id == tb.entity_id:
                    _, sub_el = _resolve_thought_slot_strings(t_act, self.core.registry)
                    if sub_el and sub_el not in seen_mel:
                        seen_mel.add(sub_el)
                        multi_els.append(sub_el)
            if len(multi_els) >= 2:
                el_str = " ".join(multi_els[:3])
        concept_vec, entity_vec, has_entity, element_vec, has_element = self._encode_slot_vecs(
            surface_hint, ent_str, el_str
        )
        pref = self.embedder(
            torch.tensor([desk_sig], dtype=torch.long, device=self.device),
            torch.tensor([tb.speech_act], dtype=torch.long, device=self.device),
            torch.tensor([pol_idx], dtype=torch.long, device=self.device),
            concept_vec=concept_vec,
            entity_vec=entity_vec,
            element_vec=element_vec,
            unk_kind_ids=torch.tensor([unk_id], dtype=torch.long, device=self.device),
            has_entity=has_entity,
            has_element=has_element,
        )
        return self._apply_metacog_calibration(pref, tb)

    def _apply_metacog_calibration(self, pref: torch.Tensor, tb: ThoughtBox) -> torch.Tensor:
        """Apply continuous `ProvenanceTrace` + `TensionVector` modulation onto prefix slots when `calibration_scale != 0`."""
        if abs(float(self.metacog.calibration_scale.item())) <= 1e-8:
            return pref
        t_vec = TensionVector(*tb.tension_trace)
        p_vec = ProvenanceTrace(
            directness=tb.provenance_trace[0],
            exception_ratio=tb.provenance_trace[1],
            is_self_constructed=tb.provenance_trace[2],
            hop_count=int(round(tb.provenance_trace[3] * 4.0)),
        )
        cal = self.metacog.calibration_vector(t_vec, p_vec, self.device).to(pref.dtype)
        out = pref.clone()
        k_slots = min(2, out.size(1))
        out[:, :k_slots, :] = out[:, :k_slots, :] + cal
        return out

    @torch.no_grad()
    def _thought_prefix(self, tb: ThoughtBox, surface_hint: str = "") -> torch.Tensor:
        if getattr(self.embedder, "desk_mode", False):
            return self._thought_prefix_from_tbs([tb] if tb.has_desk_evidence() else [], surface_hint=surface_hint)

        act_id, state_id, pol_idx = tb.to_discrete_tuple()
        ent_str, el_str = _resolve_thought_slot_strings(tb, self.core.registry)
        if (not ent_str and not el_str) and surface_hint and tb.epistemic_state != STATE_SOCIAL:
            tmp_reg = ConceptRegistry()
            tmp_ext = WorkspaceExtractor(self.lang_stats, self.tree, tmp_reg, tokenizer=self.extractor.tokenizer)
            tmp_props = tmp_ext.extract_propositions(surface_hint)
            pick_p: Proposition | None = None
            for p in tmp_props:
                if p.element_id != REL_IS_A or pick_p is None:
                    pick_p = p
            if pick_p is not None:
                tmp_tb = ThoughtBox(
                    speech_act=pick_p.speech_act,
                    epistemic_state=tb.epistemic_state,
                    meta_class=tb.meta_class,
                    entity_id=pick_p.entity_id,
                    element_id=pick_p.element_id,
                    answer_entity_id=pick_p.target_entity_id,
                )
                ent_str, el_str = _resolve_thought_slot_strings(tmp_tb, tmp_reg)

        concept_vec, entity_vec, has_entity, element_vec, has_element = self._encode_slot_vecs(
            surface_hint, ent_str, el_str
        )
        pref = self.embedder(
            torch.tensor([state_id], dtype=torch.long, device=self.device),
            torch.tensor([act_id], dtype=torch.long, device=self.device),
            torch.tensor([pol_idx], dtype=torch.long, device=self.device),
            concept_vec=concept_vec,
            entity_vec=entity_vec,
            element_vec=element_vec,
            unk_kind_ids=torch.tensor([tb.unknown_kind_id()], dtype=torch.long, device=self.device),
            has_entity=has_entity,
            has_element=has_element,
        )
        return self._apply_metacog_calibration(pref, tb)

    @staticmethod
    def _unit_overlap(a: str, b: str, tok: AnySubwordTokenizer | CharVocab | None = None) -> float:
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
            for span in _iter_mixed_spans(chunk):
                sc = _strip_punct(span)
                if not sc:
                    continue
                if all(unicodedata.category(c) in ("Lu", "Ll", "Nd") or c in ("'", "-", "_") for c in sc):
                    if _is_word_unit(sc):
                        pieces.append(sc.lower())
                elif _is_subword_tokenizer(self.vocab):
                    for u in self.vocab.tokenize_units(span):  # type: ignore[union-attr]
                        uc = _strip_punct(u).lower()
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
                        uc = _strip_punct(u).lower()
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
        if getattr(self, "extractor", None) is not None:
            clauses_rep = [cl for cl, _ in self.extractor._split_clauses_with_punct(text) if cl.strip()]
            if len(clauses_rep) >= 3:
                cl_toks: list[str] = []
                for cl_r in clauses_rep:
                    cl_toks.extend(self.extractor._content_tokens_for_registry(cl_r))
                for st, cnt in Counter(t for t in cl_toks if len(t) >= 2 or not t.isascii()).items():
                    if cnt >= 3:
                        pen += 0.85 * (cnt - 2)
        return pen

    def _thought_content_alignment_bonus(
        self,
        txt: str,
        prefix_tb: ThoughtBox,
        *,
        user_text: str = "",
        allow_unk_alignment: bool = False,
    ) -> float:
        """Language-agnostic preference for replies aligned with active WorkingDesk entity/element slots."""
        if getattr(self.embedder, "desk_mode", False) and not prefix_tb.has_desk_evidence() and not allow_unk_alignment:
            return 0.0
        if prefix_tb.epistemic_state not in (
            STATE_KNOWN, STATE_DERIVED, STATE_UNKNOWN, STATE_CONTRADICTORY, STATE_REVISED
        ):
            return 0.0
        ck_txt = _canon_key(txt)
        if not ck_txt:
            return 0.0

        reg = self.core.registry
        target_ent_surfs: list[str] = []
        if prefix_tb.entity_id is not None:
            raw_surfs = [reg.concept_name(prefix_tb.entity_id)] + [
                s for s, cid in reg.surface_to_concept.items() if cid == prefix_tb.entity_id
            ]
            seen_es: set[str] = set()
            for s in raw_surfs:
                cs = _canon_key(s)
                if len(cs) >= 2 and cs not in seen_es:
                    seen_es.add(cs)
                    target_ent_surfs.append(cs)

        target_el_surfs: list[str] = []
        target_el_toks: set[str] = set()
        true_ans_surfs: list[str] = []
        true_ans_toks: set[str] = set()
        true_raw_toks: set[str] = set()
        false_raw_surfs: list[str] = []
        false_raw_toks: set[str] = set()
        is_spec_neg = (
            prefix_tb.rule_id in ("content_specifier_mismatch", "functional_relation_conflict")
            and prefix_tb.polarity < 0
        )
        if prefix_tb.answer_entity_id is not None:
            anm = _canon_key(reg.concept_name(prefix_tb.answer_entity_id))
            if len(anm) >= 2 or (len(anm) == 1 and not anm.isascii()):
                target_el_surfs.append(anm)
                true_ans_surfs.append(anm)
                atoks = self.extractor._content_tokens_for_registry(anm) or ([anm] if len(anm) == 1 else [])
                target_el_toks.update(atoks)
                true_ans_toks.update(atoks)
        if prefix_tb.element_id is not None and prefix_tb.element_id != REL_IS_A:
            enm = reg.element_name(prefix_tb.element_id)
            esurf = prefix_tb.surface_element or reg.element_surface(prefix_tb.element_id)
            ltm_esurf = reg.element_surface(prefix_tb.element_id)
            target_el_toks.update(reg.element_tokens.get(prefix_tb.element_id, ()))
            true_raw_toks.update(reg.element_tokens.get(prefix_tb.element_id, ()))
            for raw_ltm in (ltm_esurf, enm):
                if raw_ltm and raw_ltm not in ("?", "IS_A"):
                    true_raw_toks.update(self.extractor._content_tokens_for_registry(raw_ltm))
            if is_spec_neg and prefix_tb.surface_element:
                q_parts = [p for p in prefix_tb.surface_element.split() if p]
                for qp in q_parts:
                    cqp = _canon_key(qp)
                    qpt = set(self.extractor._content_tokens_for_registry(qp))
                    is_shared_rel = (
                        cqp in {_canon_key(ltm_esurf), _canon_key(enm)}
                        or (qpt and qpt.issubset(true_raw_toks))
                    )
                    if not is_shared_rel:
                        if len(cqp) >= 2 or (len(cqp) == 1 and not cqp.isascii()):
                            false_raw_surfs.append(cqp)
                        false_raw_toks.update(qpt)
            for raw_el in (esurf, enm):
                if raw_el and raw_el not in ("?", "IS_A"):
                    target_el_toks.update(self.extractor._content_tokens_for_registry(raw_el))
                    estem, _ = self.extractor.canonical_element_stem(raw_el)
                    for cand_el in (estem, _canon_key(raw_el)):
                        if len(cand_el) >= 2 and cand_el not in target_el_surfs:
                            target_el_surfs.append(cand_el)
        if target_ent_surfs and target_el_toks:
            ent_self_toks: set[str] = set()
            for es in target_ent_surfs:
                ent_self_toks.update(self.extractor._content_tokens_for_registry(es))
                ent_self_toks.add(es)
            target_el_toks = {t for t in target_el_toks if t not in ent_self_toks}
            true_ans_toks = {t for t in true_ans_toks if t not in ent_self_toks}
            true_raw_toks = {t for t in true_raw_toks if t not in ent_self_toks}
            false_raw_toks = {t for t in false_raw_toks if t not in ent_self_toks}
        is_novel_wh_focus = False
        if prefix_tb.speech_act == ACT_ASK_WH and user_text and target_el_toks:
            u_q_toks = set(self.extractor._content_tokens_for_registry(user_text))
            novel_wh_toks = {
                t for t in target_el_toks
                if not any(self.core.ltm._token_match_pair(t, ut) for ut in u_q_toks)
            }
            if novel_wh_toks:
                is_novel_wh_focus = True
                target_el_toks = novel_wh_toks
                target_el_surfs = [
                    s for s in target_el_surfs
                    if any(nt in s for nt in novel_wh_toks)
                ]
                for nt in novel_wh_toks:
                    if (len(nt) >= 2 or not nt.isascii()) and nt not in target_el_surfs:
                        target_el_surfs.append(nt)

        allowed_ent_ids: set[int] = set()
        for aid in (prefix_tb.entity_id, prefix_tb.answer_entity_id, prefix_tb.candidate_concept_id):
            if aid is not None:
                allowed_ent_ids.add(aid)
                allowed_ent_ids.update(self.core.ltm.is_a.get(aid, ()))
        other_ents: list[str] = []
        other_els: list[str] = []
        ck_user = _canon_key(user_text) if user_text else ""
        seen_other_cids: list[int] = []
        for p in self.core.desk.propositions:
            if p.entity_id is not None and p.entity_id not in seen_other_cids:
                seen_other_cids.append(p.entity_id)
        for (ek, _), recs in self.core.ltm.claims.items():
            if ek not in seen_other_cids and any(
                not r.superseded and getattr(r, "memory_layer", "") != LAYER_PERSONALITY for r in recs
            ):
                seen_other_cids.append(ek)
        for (sub_k, _), r_i in self.core.ltm.is_a_claims.items():
            if (
                sub_k not in seen_other_cids
                and not r_i.superseded
                and getattr(r_i, "memory_layer", "") != LAYER_PERSONALITY
            ):
                seen_other_cids.append(sub_k)
        for cid_o in seen_other_cids:
            if cid_o not in allowed_ent_ids:
                onm = _canon_key(reg.concept_name(cid_o))
                if (
                    len(onm) >= 2
                    and not any(onm in te or te in onm for te in target_ent_surfs)
                    and not (ck_user and _surface_in_text(onm, ck_user))
                    and onm not in other_ents
                ):
                    other_ents.append(onm)
        for p in self.core.desk.propositions:
            if p.element_id is not None and p.element_id != REL_IS_A and p.element_id != prefix_tb.element_id:
                raw_oel = reg.element_name(p.element_id)
                if raw_oel and raw_oel != "?":
                    ostem, _ = self.extractor.canonical_element_stem(raw_oel)
                    for oel in (ostem, _canon_key(raw_oel)):
                        if len(oel) >= 2 and not any(oel in tl or tl in oel for tl in target_el_surfs) and oel not in other_els:
                            other_els.append(oel)

        bonus = 0.0
        if target_ent_surfs:
            if any(_surface_in_text(s, ck_txt) for s in target_ent_surfs):
                bonus += 0.45
                if (not prefix_tb.loop_chain_elements) and other_ents and any(_surface_in_text(s, ck_txt) for s in other_ents):
                    bonus -= 1.20
            elif other_ents and any(_surface_in_text(s, ck_txt) for s in other_ents):
                bonus -= 1.80
        if target_el_surfs or target_el_toks:
            cand_toks = set(self.extractor._content_tokens_for_registry(txt))

            def _el_hits(surfs: list[str], toks: set[str]) -> bool:
                if any(_surface_in_text(s, ck_txt) for s in surfs):
                    return True
                if toks:
                    sh_t = {
                        ct for ct in cand_toks
                        if any(self.core.ltm._token_match_pair(ct, tt) for tt in toks)
                    }
                    if len(sh_t) >= 2 or (
                        len(sh_t) >= 1
                        and (
                            is_novel_wh_focus
                            or (
                                len(toks) <= 2
                                and (prefix_tb.answer_entity_id is not None or any(any(ch.isdigit() for ch in t) for t in sh_t))
                            )
                        )
                    ):
                        return True
                return False

            if is_spec_neg:
                if true_ans_surfs or true_ans_toks:
                    true_check_surfs = true_ans_surfs
                    true_check_toks = true_ans_toks
                else:
                    q_set_check = false_raw_toks | set(
                        self.extractor._content_tokens_for_registry(user_text) if user_text else ()
                    )
                    diff_t = {
                        t for t in true_raw_toks
                        if not any(self.core.ltm._token_match_pair(t, qt) for qt in q_set_check)
                    }
                    true_check_toks = diff_t if diff_t else true_raw_toks
                    true_check_surfs = [t for t in true_check_toks if len(t) >= 2 or not t.isascii()]
                true_matched = _el_hits(true_check_surfs, true_check_toks)
                false_matched = _el_hits(
                    false_raw_surfs if false_raw_surfs else target_el_surfs,
                    false_raw_toks if false_raw_toks else target_el_toks,
                )
                _, cand_pol = self.extractor.canonical_element_stem(txt)
                if true_matched and false_matched:
                    has_bad_clause = False
                    f_surfs = false_raw_surfs if false_raw_surfs else target_el_surfs
                    f_toks = false_raw_toks if false_raw_toks else target_el_toks
                    for cl_txt, is_q_cl in self.extractor._split_clauses_with_punct(txt):
                        if is_q_cl or not cl_txt.strip():
                            continue
                        ck_cl = _canon_key(cl_txt)
                        cl_toks = set(self.extractor._content_tokens_for_registry(cl_txt))
                        _, cl_pol = self.extractor.canonical_element_stem(cl_txt)
                        cl_hits_true = any(_surface_in_text(s, ck_cl) for s in true_check_surfs) or any(
                            self.core.ltm._token_match_pair(ct, tt) for ct in cl_toks for tt in true_check_toks
                        )
                        cl_hits_false = any(_surface_in_text(s, ck_cl) for s in f_surfs) or any(
                            self.core.ltm._token_match_pair(ct, ft) for ct in cl_toks for ft in f_toks
                        )
                        if (cl_hits_true and cl_pol < 0) or (cl_hits_false and (not cl_hits_true) and cl_pol > 0):
                            has_bad_clause = True
                            break
                    bonus += -1.80 if has_bad_clause else 1.25
                elif true_matched:
                    bonus += 1.25 if cand_pol >= 0 else -1.80
                elif false_matched:
                    bonus += 1.05 if cand_pol < 0 else -1.50
                elif other_els and any(_surface_in_text(s, ck_txt) for s in other_els):
                    bonus -= 1.20
                else:
                    bonus -= 0.75
            else:
                el_matched = _el_hits(target_el_surfs, target_el_toks)
                num_mismatch = False
                if el_matched and target_el_toks and prefix_tb.epistemic_state in (
                    STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY
                ):
                    nov_nums = {
                        unicodedata.numeric(ch)
                        for t in target_el_toks for ch in t
                        if unicodedata.numeric(ch, None) is not None
                    }
                    cand_nums = {
                        unicodedata.numeric(ch)
                        for t in cand_toks for ch in t
                        if unicodedata.numeric(ch, None) is not None
                    }
                    if nov_nums and cand_nums and nov_nums.isdisjoint(cand_nums):
                        el_matched = False
                        num_mismatch = True
                if el_matched:
                    if (
                        is_novel_wh_focus
                        or prefix_tb.epistemic_state == STATE_CONTRADICTORY
                        or (
                            prefix_tb.speech_act == ACT_ASK_WH
                            and prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED)
                        )
                    ):
                        bonus += 1.45
                    else:
                        bonus += 0.85
                elif other_els and any(_surface_in_text(s, ck_txt) for s in other_els):
                    bonus -= 1.20
                elif (
                    (num_mismatch and prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY))
                    or (is_novel_wh_focus and prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED))
                ):
                    bonus -= 1.85
                elif prefix_tb.epistemic_state == STATE_CONTRADICTORY:
                    bonus -= 1.25
                elif prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED, STATE_REVISED):
                    bonus -= 0.75
        if prefix_tb.loop_chain_elements:
            cand_toks_chain = set(self.extractor._content_tokens_for_registry(txt))
            chain_hits = 0
            for ce_id, _ in list(prefix_tb.loop_chain_elements) + list(prefix_tb.loop_dual_elements):
                ce_toks = set(reg.element_tokens.get(ce_id, ()))
                ce_surf = _canon_key(reg.element_surface(ce_id) or reg.element_name(ce_id))
                if (ce_surf and _surface_in_text(ce_surf, ck_txt)) or any(
                    self.core.ltm._token_match_pair(ct, et) for ct in cand_toks_chain for et in ce_toks
                ):
                    chain_hits += 1
            bonus += min(1.80, 0.45 * chain_hits)
        return bonus

    def _self_verification_penalty(
        self,
        cand_txt: str,
        query_tb: ThoughtBox,
        *,
        has_desk_evidence: bool,
        user_text: str = "",
    ) -> float:
        """Strictly read-only self-check of candidate reply against LongTermMemory and unanswered queries."""
        if not cand_txt or not cand_txt.strip():
            return 0.0
        tmp_reg = ConceptRegistry.from_dict(self.core.registry.to_dict())
        tmp_ext = WorkspaceExtractor(self.lang_stats, self.tree, tmp_reg, tokenizer=self.extractor.tokenizer)
        cand_props = tmp_ext.extract_propositions(
            cand_txt,
            speaker_id=1,
            turn_id=self.turn_seq,
            doc_id="self_check",
        )
        penalty = 0.0
        ltm = self.core.ltm
        reg = self.core.registry
        _, sent_pol = tmp_ext.canonical_element_stem(cand_txt)

        if (
            query_tb.speech_act == ACT_ASK_WH
            and query_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED)
            and not any(iq for _, iq in tmp_ext._split_clauses_with_punct(cand_txt))
            and tmp_ext._detect_wh(cand_txt) is not None
        ):
            penalty -= 3.5

        q_focus_chk = user_text
        if user_text:
            u_sents_chk = _split_sentences_keep_punct(user_text.strip(), self.lang_stats.sentence_terminators_set() or None)
            if len(u_sents_chk) >= 2 and self.lang_stats.ends_with_question(u_sents_chk[-1]):
                q_focus_chk = u_sents_chk[-1].strip()

        if (
            user_text
            and sent_pol >= 0
            and query_tb.speech_act in (ACT_ASK_YN, ACT_ASK_WH)
            and query_tb.epistemic_state == STATE_UNKNOWN
            and any(p.speech_act == ACT_ASSERT and p.polarity > 0 for p in cand_props)
            and max(
                self._unit_overlap(cand_txt, user_text, self.vocab),
                self._unit_overlap(cand_txt, q_focus_chk, self.vocab),
            ) >= 0.55
        ):
            penalty -= 1.6

        if (
            q_focus_chk
            and sent_pol >= 0
            and query_tb.speech_act == ACT_ASK_WH
            and query_tb.epistemic_state == STATE_UNKNOWN
            and any(p.speech_act == ACT_ASSERT and p.polarity > 0 for p in cand_props)
        ):
            cand_ctoks_wh = set(tmp_ext._content_tokens_for_registry(cand_txt))
            q_ctoks_wh = set(tmp_ext._content_tokens_for_registry(q_focus_chk))
            if (
                cand_ctoks_wh
                and q_ctoks_wh
                and all(any(ltm._token_match_pair(ct, qt) for qt in q_ctoks_wh) for ct in cand_ctoks_wh)
            ):
                penalty -= 2.6

        if (
            user_text
            and query_tb.epistemic_state in (STATE_UNKNOWN, STATE_SOCIAL)
            and query_tb.entity_id is None
        ):
            ck_u_e = _canon_key(user_text)
            ck_c_e = _canon_key(cand_txt)
            for ec_id in ltm.entity_elements:
                if not any(
                    not r.superseded and r.doc_id == "chat"
                    for el_k in ltm.entity_elements.get(ec_id, ())
                    for r in ltm.claims.get((ec_id, el_k), ())
                ):
                    continue
                e_nm_u = _canon_key(reg.concept_name(ec_id))
                if (
                    len(e_nm_u) >= 2
                    and _surface_in_text(e_nm_u, ck_c_e)
                    and not _surface_in_text(e_nm_u, ck_u_e)
                ):
                    penalty -= 1.8
                    break
        elif (
            q_focus_chk
            and query_tb.epistemic_state == STATE_UNKNOWN
            and not has_desk_evidence
            and query_tb.entity_id is not None
        ):
            cand_ctoks_el = set(tmp_ext._content_tokens_for_registry(cand_txt))
            q_ctoks_el = set(tmp_ext._content_tokens_for_registry(q_focus_chk))
            if (
                len(q_ctoks_el) >= 2
                and cand_ctoks_el
                and not any(ltm._token_match_pair(ct, qt) for ct in cand_ctoks_el for qt in q_ctoks_el)
            ):
                ck_q_e = _canon_key(q_focus_chk)
                ck_c_e = _canon_key(cand_txt)
                for ec_id in ltm.entity_elements:
                    if ec_id == query_tb.entity_id:
                        continue
                    if not any(
                        not r.superseded and r.doc_id == "chat"
                        for el_k in ltm.entity_elements.get(ec_id, ())
                        for r in ltm.claims.get((ec_id, el_k), ())
                    ):
                        continue
                    e_nm_u = _canon_key(reg.concept_name(ec_id))
                    if (
                        len(e_nm_u) >= 2
                        and _surface_in_text(e_nm_u, ck_c_e)
                        and not _surface_in_text(e_nm_u, ck_q_e)
                    ):
                        penalty -= 1.8
                        break

        # Reject intra-turn self-contradictions across opposite-polarity assertions on overlapping concepts
        def _prop_pred_str(pr: Proposition) -> str:
            if pr.element_id == REL_IS_A and pr.target_entity_id is not None:
                tnm = tmp_reg.concept_name(pr.target_entity_id)
                if tnm and tnm != "?":
                    return tnm
            return pr.surface_element or pr.raw_text

        assert_props = [p for p in cand_props if p.speech_act == ACT_ASSERT and p.polarity in (-1, 1)]
        hit_intra_contra = False
        if len(assert_props) >= 2:
            for ia in range(len(assert_props)):
                pa = assert_props[ia]
                for ib in range(ia + 1, len(assert_props)):
                    pb = assert_props[ib]
                    if pa.polarity * pb.polarity >= 0:
                        continue
                    if not (pa.entity_id == pb.entity_id or pa.entity_id is None or pb.entity_id is None):
                        continue
                    ent_excl: set[str] = set()
                    same_ent = pa.entity_id is not None and pa.entity_id == pb.entity_id
                    if same_ent:
                        enm_x = tmp_reg.concept_name(pa.entity_id)
                        if enm_x and enm_x != "?":
                            ent_excl.update(tmp_ext._content_tokens_for_registry(enm_x))
                            ent_excl.add(enm_x.strip().lower())
                    src_a = _prop_pred_str(pa) if same_ent else (pa.raw_text or _prop_pred_str(pa))
                    src_b = _prop_pred_str(pb) if same_ent else (pb.raw_text or _prop_pred_str(pb))
                    ta = {
                        t for t in tmp_ext._content_tokens_for_registry(src_a)
                        if not any(ltm._token_match_pair(t, ex) for ex in ent_excl)
                    }
                    tb_s = {
                        t for t in tmp_ext._content_tokens_for_registry(src_b)
                        if not any(ltm._token_match_pair(t, ex) for ex in ent_excl)
                    }
                    if ta and tb_s and any(ltm._token_match_pair(x, y) for x in ta for y in tb_s):
                        penalty -= 2.5
                        hit_intra_contra = True
                        break
                if hit_intra_contra:
                    break
        if not hit_intra_contra:
            cl_list = [
                cl.strip()
                for cl, is_q_cl in tmp_ext._split_clauses_with_punct(cand_txt)
                if cl.strip() and not is_q_cl
            ]
            if len(cl_list) >= 2:
                found_cl_contra = False
                for ia in range(len(cl_list)):
                    ca = cl_list[ia]
                    sta, pola = tmp_ext.canonical_element_stem(ca)
                    if pola == 0:
                        continue
                    ta_c = set(tmp_ext._content_tokens_for_registry(ca))
                    n_ua = len(segment_units(ca, self.vocab))
                    for ib in range(ia + 1, len(cl_list)):
                        cb = cl_list[ib]
                        stb, polb = tmp_ext.canonical_element_stem(cb)
                        if pola * polb >= 0:
                            continue
                        tb_c = set(tmp_ext._content_tokens_for_registry(cb))
                        min_sl = min(len(sta), len(stb))
                        cp_len = 0
                        for xch, ych in zip(sta, stb):
                            if xch == ych:
                                cp_len += 1
                            else:
                                break
                        short_pair = (
                            max(n_ua, len(segment_units(cb, self.vocab))) <= 3
                            and min_sl >= 2
                            and (cp_len / min_sl) >= 0.5
                        )
                        tok_overlap_cl = (
                            bool(ta_c)
                            and bool(tb_c)
                            and max(len(ta_c), len(tb_c)) <= 2
                            and any(ltm._token_match_pair(x, y) for x in ta_c for y in tb_c)
                        )
                        if tok_overlap_cl or short_pair:
                            penalty -= 2.5
                            found_cl_contra = True
                            break
                    if found_cl_contra:
                        break

        def _has_ancestor(start_id: int, target_id: int, max_depth: int = 3) -> bool:
            visited = {start_id}
            frontier = [(start_id, 0)]
            while frontier:
                cur, d = frontier.pop(0)
                if cur != start_id and cur == target_id:
                    return True
                if d >= max_depth:
                    continue
                for par in ltm.is_a.get(cur, ()):
                    if par == target_id:
                        return True
                    if par not in visited:
                        visited.add(par)
                        frontier.append((par, d + 1))
            return False

        has_doc_facts = any(
            not r.superseded and r.doc_id != "chat"
            for recs in ltm.claims.values()
            for r in recs
        )
        has_factual_profile = has_doc_facts or (
            query_tb.entity_id is not None
            and (
                bool(ltm.is_a.get(query_tb.entity_id))
                or sum(
                    1
                    for (ek, _), recs in ltm.claims.items()
                    if ek == query_tb.entity_id
                    for r in recs
                    if not r.superseded and r.speaker_id == 0 and r.turn_id < self.turn_seq
                ) >= 2
            )
        )

        for p in cand_props:
            if p.speech_act == ACT_ASK_YN:
                cid_q: int | None = None
                if p.entity_id is not None:
                    c_surf_q = tmp_reg.concept_name(p.entity_id)
                    if c_surf_q and c_surf_q != "?":
                        cid_q = reg.surface_to_concept.get(c_surf_q)
                elif query_tb.entity_id is not None:
                    cid_q = query_tb.entity_id
                if cid_q is not None and p.element_id == REL_IS_A and p.target_entity_id is not None:
                    tgt_surf_q = tmp_reg.concept_name(p.target_entity_id)
                    tgt_cid_q = reg.surface_to_concept.get(tgt_surf_q) if tgt_surf_q and tgt_surf_q != "?" else None
                    if tgt_cid_q is not None and any(
                        not r.superseded and r.polarity > 0 and r.target_entity_id == tgt_cid_q
                        and (r.doc_id != "chat" or r.turn_id < self.turn_seq)
                        for r in ltm.relations.get((cid_q, REL_IS_A), ())
                    ):
                        penalty -= 2.0
                if query_tb.epistemic_state == STATE_CONTRADICTORY and query_tb.surface_element:
                    p_nums_q = {
                        unicodedata.numeric(ch)
                        for ch in (p.raw_text or "")
                        if unicodedata.numeric(ch, None) is not None
                    }
                    tb_nums_q = {
                        unicodedata.numeric(ch)
                        for ch in query_tb.surface_element
                        if unicodedata.numeric(ch, None) is not None
                    }
                    if p_nums_q and tb_nums_q and p_nums_q.isdisjoint(tb_nums_q):
                        penalty -= 2.2
                if (
                    query_tb.epistemic_state == STATE_KNOWN
                    and query_tb.polarity < 0
                    and query_tb.rule_id == "content_specifier_mismatch"
                    and query_tb.element_id is not None
                ):
                    true_surf_q = reg.element_surface(query_tb.element_id) or ""
                    p_nums_k = {
                        unicodedata.numeric(ch)
                        for ch in (p.raw_text or "")
                        if unicodedata.numeric(ch, None) is not None
                    }
                    true_nums_k = {
                        unicodedata.numeric(ch)
                        for ch in true_surf_q
                        if unicodedata.numeric(ch, None) is not None
                    }
                    if p_nums_k and true_nums_k and p_nums_k.isdisjoint(true_nums_k):
                        penalty -= 2.5
                continue
            if p.speech_act != ACT_ASSERT or p.polarity not in (-1, 1):
                continue
            cid: int | None = None
            if p.entity_id is not None:
                c_surf = tmp_reg.concept_name(p.entity_id)
                if c_surf and c_surf != "?":
                    cid = reg.surface_to_concept.get(c_surf)
                    if (
                        cid is None
                        and has_desk_evidence
                        and query_tb.epistemic_state in (
                            STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY, STATE_REVISED
                        )
                        and not query_tb.loop_chain_elements
                        and len(c_surf) >= 2
                    ):
                        pron_soc_low = {
                            x.lower()
                            for x in (self.lang_stats.anaphoric_pronouns + self.lang_stats.social_prototypes)
                            if x
                        }
                        if c_surf.lower() not in pron_soc_low:
                            c_surf_toks = set(tmp_ext._content_tokens_for_registry(c_surf))
                            ctx_lbl_toks: set[str] = set()
                            for _, h_tx in self.history_turns:
                                ctx_lbl_toks.update(tmp_ext._content_tokens_for_registry(h_tx))
                            for c_lbl in reg.concept_labels:
                                if c_lbl and c_lbl != "?":
                                    ctx_lbl_toks.update(tmp_ext._content_tokens_for_registry(c_lbl))
                            if c_surf_toks and not any(
                                ltm._token_match_pair(ct, kt) for ct in c_surf_toks for kt in ctx_lbl_toks
                            ):
                                penalty -= 2.0
            elif query_tb.entity_id is not None:
                cid = query_tb.entity_id

            if p.element_id == REL_IS_A:
                if cid is not None and p.target_entity_id is not None:
                    tgt_surf = tmp_reg.concept_name(p.target_entity_id)
                    tgt_cid = reg.surface_to_concept.get(tgt_surf) if tgt_surf and tgt_surf != "?" else None
                    if tgt_cid is not None:
                        if p.polarity < 0 and _has_ancestor(cid, tgt_cid):
                            penalty -= 2.2
                        elif (
                            p.polarity > 0
                            and bool(ltm.is_a.get(cid))
                            and tgt_cid != cid
                            and not _has_ancestor(cid, tgt_cid)
                            and not _has_ancestor(tgt_cid, cid)
                            and ltm.relation_state(cid, REL_IS_A, tgt_cid)[0] <= 0
                        ):
                            penalty -= 2.2
                    elif tgt_surf and tgt_surf != "?" and p.polarity > 0 and has_desk_evidence and bool(ltm.is_a.get(cid)):
                        tgt_toks = set(tmp_ext._content_tokens_for_registry(tgt_surf))
                        matches_known_anc = any(
                            reg.concept_name(aid) and reg.concept_name(aid) != "?" and (
                                _canon_key(reg.concept_name(aid)) == _canon_key(tgt_surf)
                                or (tgt_toks and any(
                                    ltm._token_match_pair(tt, at)
                                    for tt in tgt_toks
                                    for at in self.extractor._content_tokens_for_registry(reg.concept_name(aid))
                                ))
                            )
                            for aid in ltm.is_a.get(cid, ())
                        )
                        if not matches_known_anc:
                            penalty -= 2.2
                continue

            if p.element_id is None:
                continue
            el_surf = tmp_reg.element_name(p.element_id)
            eid = reg.surface_to_element.get(el_surf) if el_surf and el_surf != "?" else None

            cur_pol = 0
            if cid is not None and eid is not None:
                cur_pol, _ = ltm.belief_state(cid, eid)
                if cur_pol == 0:
                    cur_pol, _, _ = ltm.derive_by_induced_rules(cid, eid)
                if cur_pol == 0 and self.core.knowledge.enable_innate_inheritance:
                    cur_pol, _ = ltm.derive_inherited(cid, eid)
                if cur_pol != 0 and cur_pol == -p.polarity:
                    penalty -= 2.2
                if cid is not None and eid is not None and p.target_entity_id is not None and p.polarity > 0:
                    tgt_surf_r = tmp_reg.concept_name(p.target_entity_id)
                    tgt_cid_r = reg.surface_to_concept.get(tgt_surf_r) if tgt_surf_r and tgt_surf_r != "?" else None
                    if tgt_cid_r is not None and ltm.conflicting_relation_claims(cid, eid, tgt_cid_r):
                        penalty -= 2.2
            if cid is not None and cur_pol == 0:
                cand_toks = set(tmp_ext._content_tokens_for_registry(p.surface_element or p.raw_text))
                c_name_toks: set[str] = set()
                c_nm = reg.concept_name(cid)
                if c_nm and c_nm != "?":
                    c_name_toks.update(tmp_ext._content_tokens_for_registry(c_nm))
                    c_name_toks.add(c_nm.strip().lower())
                cand_core = {t for t in cand_toks if not any(ltm._token_match_pair(t, et) for et in c_name_toks)}
                if cand_core:
                    for ec in ltm.entity_elements.get(cid, ()):
                        if ec < 0:
                            continue
                        act_neg = [c for c in ltm.active_claims(cid, ec) if c.polarity < 0]
                        if act_neg and p.polarity > 0:
                            neg_toks = {
                                t for t in reg.element_tokens.get(ec, ())
                                if not any(ltm._token_match_pair(t, et) for et in c_name_toks)
                            }
                            if neg_toks and all(
                                any(ltm._token_match_pair(nt, ct) for ct in cand_core)
                                for nt in neg_toks
                            ):
                                penalty -= 2.5
                                break
                        act_ec = [c for c in ltm.active_claims(cid, ec) if c.polarity > 0]
                        if not act_ec:
                            continue
                        act_toks = {
                            t for t in reg.element_tokens.get(ec, ())
                            if not any(ltm._token_match_pair(t, et) for et in c_name_toks)
                        }
                        if not act_toks:
                            continue
                        sh_c = {t for t in cand_core if any(ltm._token_match_pair(t, at) for at in act_toks)}
                        if len(sh_c) >= 1:
                            qd = {t for t in cand_core if not any(ltm._token_match_pair(t, st) for st in sh_c)}
                            cd = {t for t in act_toks if not any(ltm._token_match_pair(t, st) for st in sh_c)}
                            q_num_vals = {
                                unicodedata.numeric(ch)
                                for t in qd for ch in t
                                if unicodedata.numeric(ch, None) is not None
                            }
                            c_num_vals = {
                                unicodedata.numeric(ch)
                                for t in cd for ch in t
                                if unicodedata.numeric(ch, None) is not None
                            }
                            if p.polarity > 0:
                                has_num_conf = bool(q_num_vals) and bool(c_num_vals) and q_num_vals.isdisjoint(c_num_vals)
                                if has_num_conf or (
                                    qd
                                    and cd
                                    and qd.isdisjoint(cd)
                                    and len(sh_c) >= 1
                                    and min(len(qd), len(cd)) == 1
                                    and max(len(qd), len(cd)) <= 2
                                ):
                                    penalty -= 2.2
                                    break
                            elif p.polarity < 0 and min(len(qd), len(cd)) <= 1 and max(len(qd), len(cd)) <= 2:
                                q_num_n = {
                                    unicodedata.numeric(ch)
                                    for t in (sh_c | qd) for ch in t
                                    if unicodedata.numeric(ch, None) is not None
                                }
                                c_num_n = {
                                    unicodedata.numeric(ch)
                                    for t in (sh_c | cd) for ch in t
                                    if unicodedata.numeric(ch, None) is not None
                                }
                                if (not q_num_n) or (not c_num_n) or q_num_n == c_num_n:
                                    penalty -= 2.5
                                    break

            if cid is not None and p.polarity < 0:
                for cand_surf in (el_surf, _canon_key(p.surface_element)):
                    if cand_surf and cand_surf != "?":
                        anc_cid = reg.surface_to_concept.get(cand_surf)
                        if anc_cid is not None and _has_ancestor(cid, anc_cid):
                            penalty -= 2.2
                            break
            elif cid is not None and p.polarity > 0 and has_desk_evidence and bool(ltm.is_a.get(cid)):
                for cand_surf in (el_surf, _canon_key(p.surface_element)):
                    if cand_surf and cand_surf != "?":
                        anc_cid = reg.surface_to_concept.get(cand_surf)
                        if (
                            anc_cid is not None
                            and anc_cid != cid
                            and not _has_ancestor(cid, anc_cid)
                            and not _has_ancestor(anc_cid, cid)
                            and ltm.relation_state(cid, REL_IS_A, anc_cid)[0] <= 0
                        ):
                            penalty -= 2.2
                            break

            if (
                (not has_desk_evidence)
                and has_factual_profile
                and query_tb.speech_act in (ACT_ASK_YN, ACT_ASK_WH)
                and query_tb.epistemic_state == STATE_UNKNOWN
                and query_tb.entity_id is not None
                and cid == query_tb.entity_id
                and cur_pol == 0
                and p.polarity > 0
                and sent_pol >= 0
            ):
                cand_toks_unk = set(tmp_ext._content_tokens_for_registry(p.raw_text))
                u_q_all = (
                    set(tmp_ext._content_tokens_for_registry(user_text))
                    if user_text
                    else set(tmp_ext._content_tokens_for_registry(query_tb.surface_element))
                )
                ent_excl_unk: set[str] = set()
                c_nm_unk = reg.concept_name(cid)
                if c_nm_unk and c_nm_unk != "?":
                    ent_excl_unk.update(tmp_ext._content_tokens_for_registry(c_nm_unk))
                    ent_excl_unk.add(c_nm_unk.strip().lower())
                novel_unk_toks = {
                    ct for ct in cand_toks_unk
                    if not any(ltm._token_match_pair(ct, ut) for ut in (u_q_all | ent_excl_unk))
                }
                p_has_num = any(unicodedata.numeric(ch, None) is not None for ch in p.raw_text)
                if (
                    (query_tb.element_id is not None and eid == query_tb.element_id)
                    or p_has_num
                    or bool(novel_unk_toks)
                ):
                    penalty -= 2.2

        pron_excl_sc = {
            x.lower()
            for x in (
                self.lang_stats.anaphoric_pronouns
                + self.lang_stats.social_prototypes
                + self.lang_stats.discourse_openers
            )
            if x
        }

        # Guard against contradicting assistant's own prior positive claims in open free chat
        if not has_desk_evidence and self.history_turns:
            user_ask_neg = bool(user_text and self.extractor.canonical_element_stem(user_text)[1] < 0)
            if not user_ask_neg:
                asst_pos_toks: set[str] = set()
                for h_sp, h_tx in self.history_turns[-6:]:
                    if h_sp != 1 or not h_tx:
                        continue
                    h_reg = tmp_reg.__class__()
                    h_ext = WorkspaceExtractor(self.lang_stats, None, h_reg, tokenizer=self.vocab)
                    h_props = h_ext.extract_propositions(h_tx, speaker_id=1, turn_id=0, doc_id="self_hist")
                    if not h_props or any(hp.polarity < 0 for hp in h_props):
                        continue
                    for hp in h_props:
                        if hp.speech_act != ACT_ASSERT or hp.polarity <= 0:
                            continue
                        if hp.surface_element:
                            for t in h_ext._content_tokens_for_registry(hp.surface_element):
                                if t not in pron_excl_sc and not (t.isascii() and len(t) < 2):
                                    asst_pos_toks.add(t)
                        if hp.entity_id is not None:
                            h_enm = h_reg.concept_name(hp.entity_id)
                            if h_enm and h_enm != "?" and not hp.surface_element:
                                for t in h_ext._content_tokens_for_registry(h_enm):
                                    if t not in pron_excl_sc and not (t.isascii() and len(t) < 2):
                                        asst_pos_toks.add(t)
                            elif h_enm and h_enm != "?" and not any(
                                hp2 is not hp and hp2.entity_id == hp.entity_id and hp2.surface_element
                                for hp2 in h_props
                            ):
                                for t in h_ext._content_tokens_for_registry(h_enm):
                                    if t not in pron_excl_sc and not (t.isascii() and len(t) < 2):
                                        asst_pos_toks.add(t)
                if asst_pos_toks:
                    for p_sc in cand_props:
                        if p_sc.speech_act != ACT_ASSERT or p_sc.polarity >= 0:
                            continue
                        subj_excl: set[str] = set()
                        if p_sc.entity_id is not None:
                            p_enm = tmp_reg.concept_name(p_sc.entity_id)
                            if p_enm and p_enm != "?":
                                subj_excl.update(tmp_ext._content_tokens_for_registry(p_enm))
                        p_raw_src = p_sc.raw_text or p_sc.surface_element
                        p_self_toks = {
                            t for t in tmp_ext._content_tokens_for_registry(p_raw_src)
                            if t not in pron_excl_sc
                            and t not in subj_excl
                            and not (t.isascii() and len(t) < 2)
                        }
                        if p_sc.sent_idx >= 0:
                            for p_peer in cand_props:
                                if (
                                    p_peer is not p_sc
                                    and p_peer.sent_idx == p_sc.sent_idx
                                    and (
                                        p_peer.entity_id == p_sc.entity_id
                                        or p_sc.entity_id is None
                                        or p_peer.entity_id is None
                                    )
                                ):
                                    peer_src = p_peer.surface_element or p_peer.raw_text
                                    for t in tmp_ext._content_tokens_for_registry(peer_src):
                                        if (
                                            t not in pron_excl_sc
                                            and t not in subj_excl
                                            and not (t.isascii() and len(t) < 2)
                                        ):
                                            p_self_toks.add(t)
                        if p_self_toks and any(
                            ltm._token_match_pair(pt, at) for pt in p_self_toks for at in asst_pos_toks
                        ):
                            penalty -= 2.5
                            break

        # Guard against affirming a concept negated in the current user turn (`not A, B`)
        if user_text and not any(p.speech_act == ACT_ASSERT and p.polarity < 0 for p in cand_props):
            u_reg_sv = tmp_reg.__class__()
            u_ext_sv = WorkspaceExtractor(self.lang_stats, None, u_reg_sv, tokenizer=self.vocab)
            u_props_sv = u_ext_sv.extract_propositions(user_text, speaker_id=0, turn_id=0, doc_id="u_sv")
            u_neg_toks: set[str] = set()
            u_pos_toks: set[str] = set()
            for up in u_props_sv:
                if up.speech_act != ACT_ASSERT or not up.surface_element:
                    continue
                for t in u_ext_sv._content_tokens_for_registry(up.surface_element):
                    if t in pron_excl_sc or (t.isascii() and len(t) < 2):
                        continue
                    if up.polarity < 0:
                        u_neg_toks.add(t)
                    elif up.polarity > 0:
                        u_pos_toks.add(t)
            u_neg_only = {
                t for t in u_neg_toks
                if not any(ltm._token_match_pair(t, pt) for pt in u_pos_toks)
            }
            if u_neg_only:
                for p_pos in cand_props:
                    if p_pos.speech_act != ACT_ASSERT or p_pos.polarity <= 0:
                        continue
                    pos_src = p_pos.raw_text or p_pos.surface_element
                    pos_toks = {
                        t for t in tmp_ext._content_tokens_for_registry(pos_src)
                        if t not in pron_excl_sc and not (t.isascii() and len(t) < 2)
                    }
                    if pos_toks and any(
                        ltm._token_match_pair(ct, nt) for ct in pos_toks for nt in u_neg_only
                    ):
                        penalty -= 2.5
                        break

        return max(-4.0, penalty)

    def _is_grounded_unknown(
        self,
        tb: ThoughtBox,
        override_thought: ThoughtBox | None,
        *,
        current_turn_id: int | None = None,
        explicit_entity: bool = True,
    ) -> bool:
        """True iff UNKNOWN corresponds to an explicit override, silent reading, or prior-turn LTM entity/element."""
        if override_thought is not None:
            return True
        has_doc_facts = any(
            not r.superseded and r.doc_id != "chat"
            for recs in self.core.ltm.claims.values()
            for r in recs
        )
        if has_doc_facts:
            return True
        if not explicit_entity:
            return False

        def _is_prior_active(r) -> bool:
            return (not r.superseded) and (
                r.doc_id != "chat" or current_turn_id is None or r.turn_id < current_turn_id
            )

        ltm_ents = {
            sub_id
            for (sub_id, _), r in self.core.ltm.is_a_claims.items()
            if _is_prior_active(r)
        } | {
            eid
            for (eid, _), recs in self.core.ltm.claims.items()
            if any(_is_prior_active(r) for r in recs)
        }
        if tb.entity_id in ltm_ents:
            return True
        ltm_els = {
            lid
            for (_, lid), recs in self.core.ltm.claims.items()
            if lid != REL_IS_A and any(_is_prior_active(r) for r in recs)
        }
        return tb.element_id in ltm_els

    def _resolve_causal_element_id(self, raw_surf: str) -> int:
        """Resolve a causal node surface onto existing LTM element IDs before registering a new one."""
        reg = self.core.registry
        stem, el_surf, _ = self.extractor.canonical_element_surface(raw_surf)
        cand_toks = self.extractor._content_tokens_for_registry(raw_surf)
        for key in (stem, el_surf.lower(), raw_surf.strip().lower()):
            if key and key in reg.surface_to_element:
                eid = reg.surface_to_element[key]
                if eid != REL_IS_A:
                    return eid
        if cand_toks:
            best_eid: int | None = None
            best_score = 0.0
            for eid, old_toks in reg.element_tokens.items():
                if eid == REL_IS_A or not old_toks:
                    continue
                hits = sum(
                    1
                    for ct in cand_toks
                    if any(self.core.ltm._token_match_pair(ct, ot) for ot in old_toks)
                )
                score = hits / float(max(len(cand_toks), len(old_toks)))
                if hits >= 1 and (hits == len(old_toks) or hits == len(cand_toks) or score >= 0.50) and score > best_score:
                    best_score = score
                    best_eid = eid
            if best_eid is not None:
                return best_eid
        if self.concept_jepa is not None and reg.element_surfaces:
            best_j_eid: int | None = None
            best_j_sim = 0.78
            for eid, old_surf in reg.element_surfaces.items():
                if eid == REL_IS_A or not old_surf:
                    continue
                sim = self.concept_jepa.cosine_similarity_texts(raw_surf, old_surf, self.vocab, self.lm, self.device)
                if sim > best_j_sim:
                    best_j_sim = sim
                    best_j_eid = eid
            if best_j_eid is not None:
                return best_j_eid
        eff_stem = stem or raw_surf.strip().lower()
        eff_surf = el_surf or raw_surf.strip()
        return self.extractor._register_element_with_tokens(eff_stem, eff_surf, pol=1, raw_pred=raw_surf)

    def _record_assistant_inquiry_state(self, tb: ThoughtBox, reply: str) -> None:
        """Record the assistant's structural UNKNOWN inquiry reply for next-turn ellipsis resolution."""
        if int(tb.epistemic_state) == STATE_UNKNOWN and (bool(tb.inquiry_text) or tb.inquiry_entity_id is not None):
            self._last_assistant_inquiry_text = (reply or "").strip()
        else:
            self._last_assistant_inquiry_text = ""

    def _should_use_speech_realizer(self, tb: ThoughtBox) -> bool:
        """Gate for SpeechRealizer v1+: epistemic/grounded turns and grounded WH unknowns (chitchat stays on base LM)."""
        if self.speech_realizer is None:
            return False
        if tb.speech_act == ACT_ASK_WH:
            if tb.epistemic_state != STATE_UNKNOWN or tb.entity_id is None:
                return False
            if (
                tb.entity_id in self.core.ltm.entity_elements
                or tb.entity_id in self.core.ltm.is_a
                or tb.entity_id in self.core.ltm._morph_partners()
            ):
                return True
            ent_nm = (self.core.registry.concept_name(tb.entity_id) or "").strip() if self.core.registry is not None else ""
            if ent_nm and self.core.morph_suffixes:
                known_cids = set(self.core.ltm.entity_elements.keys()) | set(self.core.ltm.is_a.keys())
                for pars in self.core.ltm.is_a.values():
                    known_cids.update(pars)
                for recs in self.core.ltm.relations.values():
                    for rec in recs:
                        if not rec.superseded and rec.target_entity_id is not None:
                            known_cids.add(rec.target_entity_id)
                for cid in known_cids:
                    pk = (min(tb.entity_id, cid), max(tb.entity_id, cid))
                    if self.core.ltm.tentative_identity_pairs.get(pk) == "DIFFERENT":
                        continue
                    other_nm = (self.core.registry.concept_name(cid) or "").strip()
                    if other_nm and self.core.ltm.morph_decomposition(ent_nm, other_nm, self.core.morph_suffixes):
                        return True
            return False
        if tb.speech_act not in (ACT_ASK_YN, ACT_ASSERT, ACT_REVISE):
            return False
        if tb.epistemic_state not in (
            STATE_KNOWN,
            STATE_DERIVED,
            STATE_UNKNOWN,
            STATE_CONTRADICTORY,
            STATE_REVISED,
        ):
            return False
        if tb.epistemic_state != STATE_UNKNOWN:
            return True
        if tb.speech_act == ACT_ASK_YN or bool(tb.inquiry_text):
            return True
        return tb.entity_id is not None and (
            tb.entity_id in self.core.ltm.entity_elements or tb.entity_id in self.core.ltm.is_a
        )

    def _extract_turn_props_with_mode(self, user_text: str, *, speaker_id: int, turn_id: int, doc_id: str) -> list[Proposition]:
        """Extract turn propositions according to `self.extractor_mode` (`statistical` / `neural` / `hybrid`)."""
        if self.reading_extractor is not None and getattr(self.reading_extractor, "version", 3) >= 4:
            from models.reading_extractor import resolve_prev_subjects

            wants_roster = bool(
                getattr(self.reading_extractor, "use_roster", False)
                or getattr(self.reading_extractor, "version", 3) == 5
            )
            reg = getattr(getattr(self, "core", None), "registry", None)
            prev_user = ""
            for spk_h, txt_h in reversed(self.history_turns[:-1]):
                if spk_h == 0 and txt_h.strip():
                    prev_user = txt_h.strip()
                    break
            sents = _split_sentences_keep_punct(user_text) or [user_text.strip()]
            per_sent_props: list[list[Proposition]] = []
            per_sent_wh_facts: list[list[tuple[dict[str, Any], int | None]]] = []
            flat_props: list[Proposition] = []
            prev_turn_eid: int | None = None
            if prev_user:
                last_em = getattr(self, "_last_turn_emitted_entity_id", None)
                prev_turn_eid = (
                    last_em
                    if last_em is not None
                    else getattr(getattr(getattr(self, "core", None), "desk", None), "active_entity_id", None)
                )
            last_ent_id: int | None = prev_turn_eid
            last_subj_str: str | None = (
                (reg.concept_name(prev_turn_eid) or "").strip() or None
                if (prev_turn_eid is not None and reg is not None)
                else None
            )
            if last_subj_str == "?":
                last_subj_str = None
            asst_inq = (getattr(self, "_last_assistant_inquiry_text", "") or "").strip()
            if prev_user and asst_inq:
                prev_u_head = (_split_sentences_keep_punct(prev_user) or [prev_user])[0]
                prev = f"{prev_u_head} {asst_inq}".strip()
            else:
                prev = prev_user or asst_inq
            for s_idx, sent in enumerate(sents):
                self._v4_total_sents += 1
                raw_facts = (
                    self.reading_extractor.extract(
                        sent, prev, roster=self._active_ltm_roster(flat_props, sent=sent, prev=prev)
                    )
                    if wants_roster
                    else self.reading_extractor.extract(sent, prev)
                )
                facts, last_subj_str = resolve_prev_subjects(raw_facts, last_subj_str)
                sent_props: list[Proposition] = []
                sent_wh: list[tuple[dict[str, Any], int | None]] = []
                for f in facts:
                    act_f = str(f.get("act", "A") or "A").strip() or "A"
                    subj_f = str(f.get("subject", "") or "").strip()
                    if act_f == "W":
                        if subj_f == "@prev":
                            ent_w = last_ent_id
                        elif subj_f and subj_f != "-":
                            ent_w, cname_w = self._wh_entity_and_name(subj_f)
                            if ent_w is not None:
                                last_ent_id = ent_w
                                if cname_w:
                                    last_subj_str = cname_w
                        else:
                            ent_w = None
                        sent_wh.append((f, ent_w))
                        continue
                    pr = self._reading_fact_to_prop(
                        f,
                        sent,
                        s_idx=s_idx,
                        doc_id=doc_id,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        utterance_id=turn_id,
                        is_v4=True,
                        prev_entity_id=last_ent_id,
                        allow_desk_prev=bool(prev_user),
                    )
                    if pr is not None:
                        sent_props.append(pr)
                        flat_props.append(pr)
                        if pr.entity_id is not None:
                            last_ent_id = pr.entity_id
                per_sent_wh_facts.append(sent_wh)
                per_sent_props.append(sent_props)
                prev = sent

            any_v4 = any(bool(sp) for sp in per_sent_props)
            out_props: list[Proposition] = []
            for s_idx, (sent, sent_props, wh_facts) in enumerate(zip(sents, per_sent_props, per_sent_wh_facts)):
                has_wh = bool(wh_facts)
                is_q_sent = sent.rstrip().endswith(("?", "\uff1f"))
                if has_wh or (not sent_props and (not any_v4 or is_q_sent)):
                    self._v4_fallback_sents += 1
                    stat_sent = self.extractor.extract_propositions(
                        sent,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        lm=self.lm,
                        projector=self.projector,
                        vocab=self.vocab,
                        device=self.device,
                        core=self.core,
                    )
                    for sp in stat_sent:
                        sp.sent_idx = s_idx
                        sp.utterance_id = turn_id
                    if has_wh:
                        wh_only = [sp for sp in stat_sent if sp.speech_act == ACT_ASK_WH]
                        if wh_only:
                            sent_props.extend(wh_only)
                        else:
                            for _, ent_w in wh_facts:
                                sent_props.append(
                                    Proposition(
                                        ACT_ASK_WH,
                                        entity_id=ent_w,
                                        element_id=None,
                                        polarity=0,
                                        speaker_id=speaker_id,
                                        turn_id=turn_id,
                                        doc_id=doc_id,
                                        raw_text=sent,
                                        sent_idx=s_idx,
                                        utterance_id=turn_id,
                                    )
                                )
                    else:
                        sent_props.extend(stat_sent)
                out_props.extend(sent_props)
            final_last_eid = last_ent_id
            if final_last_eid is None:
                for op in reversed(out_props):
                    if op.entity_id is not None:
                        final_last_eid = op.entity_id
                        break
            if final_last_eid is not None:
                self._last_turn_emitted_entity_id = final_last_eid
            return out_props
        use_neural = self.neural_extractor is not None and self.extractor_mode in ("neural", "hybrid")
        if not use_neural:
            return self.extractor.extract_propositions(
                user_text,
                speaker_id=speaker_id,
                turn_id=turn_id,
                doc_id=doc_id,
                lm=self.lm,
                projector=self.projector,
                vocab=self.vocab,
                device=self.device,
                core=self.core,
            )

        assert self.neural_extractor is not None
        n_props, _, _ = self.neural_extractor.extract_propositions_and_causal(
            user_text,
            self.extractor,
            self.vocab,
            self.lm,
            self.device,
            speaker_id=speaker_id,
            turn_id=turn_id,
            doc_id=doc_id,
        )
        if self.extractor_mode == "neural":
            if n_props:
                return self._align_props_with_jepa_ltm(n_props)
            return [Proposition(ACT_SOCIAL, speaker_id=speaker_id, turn_id=turn_id, doc_id=doc_id, raw_text=user_text)]

        stat_props = self.extractor.extract_propositions(
            user_text,
            speaker_id=speaker_id,
            turn_id=turn_id,
            doc_id=doc_id,
            lm=self.lm,
            projector=self.projector,
            vocab=self.vocab,
            device=self.device,
            core=self.core,
        )
        if not stat_props:
            return self._align_props_with_jepa_ltm(n_props)
        merged = list(stat_props)
        for np in n_props:
            matched_idx = None
            for idx_sp, sp in enumerate(merged):
                if (
                    sp.sent_idx == np.sent_idx
                    and sp.entity_id == np.entity_id
                    and sp.entity_id is not None
                    and sp.element_id == np.element_id
                ):
                    matched_idx = idx_sp
                    break
            if matched_idx is None and np.entity_id is not None:
                if np.speech_act in (ACT_ASK_YN, ACT_ASK_WH):
                    for idx_sp, sp in enumerate(merged):
                        if (
                            sp.sent_idx == np.sent_idx
                            and sp.entity_id == np.entity_id
                            and sp.speech_act in (ACT_ASK_YN, ACT_ASK_WH)
                        ):
                            matched_idx = idx_sp
                            break
                elif np.speech_act == ACT_ASSERT and np.element_id != REL_IS_A:
                    same_sent_asserts = [
                        sp for sp in merged
                        if sp.sent_idx == np.sent_idx
                        and sp.entity_id == np.entity_id
                        and sp.speech_act == ACT_ASSERT
                        and sp.element_id != REL_IS_A
                    ]
                    has_neg_assert = any(sp.polarity < 0 for sp in same_sent_asserts)
                    if not has_neg_assert and len(same_sent_asserts) <= 1:
                        for idx_sp, sp in enumerate(merged):
                            if (
                                sp.sent_idx == np.sent_idx
                                and sp.entity_id == np.entity_id
                                and sp.speech_act == ACT_ASSERT
                                and sp.element_id != REL_IS_A
                            ):
                                matched_idx = idx_sp
                                break
            if matched_idx is not None:
                sp_old = merged[matched_idx]
                if sp_old.speech_act == ACT_ASSERT and sp_old.element_id != REL_IS_A and np.speech_act == ACT_ASSERT and sp_old.polarity > 0 and np.polarity < 0:
                    merged[matched_idx] = replace(sp_old, polarity=np.polarity, element_id=np.element_id, surface_element=np.surface_element)
                elif sp_old.speech_act in (ACT_ASK_YN, ACT_ASK_WH) and np.element_id is not None and sp_old.element_id != REL_IS_A and np.element_id == REL_IS_A:
                    merged[matched_idx] = replace(sp_old, element_id=REL_IS_A, target_entity_id=np.target_entity_id)
            elif np.entity_id is not None:
                sent_stat = [sp for sp in stat_props if sp.sent_idx == np.sent_idx]
                stat_only_q = bool(sent_stat) and all(sp.speech_act in (ACT_ASK_YN, ACT_ASK_WH) for sp in sent_stat)
                if not (np.speech_act == ACT_ASSERT and stat_only_q):
                    merged.append(np)
        return self._align_props_with_jepa_ltm(merged)

    @property
    def extractor_mode(self) -> str:
        return self._extractor_mode

    @extractor_mode.setter
    def extractor_mode(self, mode: str) -> None:
        if mode == "auto":
            self._extractor_mode = "hybrid" if self.neural_extractor is not None else "statistical"
        else:
            self._extractor_mode = mode

    def attach_atomic_matcher(self, path: str | Path, *, min_confidence: float | None = None) -> None:
        """Load the learned 1-to-1 atomic proposition matcher and hand it to the thinking core.

        `min_confidence` None -> the dev-selected floor stored in the checkpoint (`extra.min_confidence`, else 0.0)."""
        from models.atomic_matcher import load_atomic_matcher

        self.atomic_matcher_path = Path(path)
        self.core.knowledge.atomic_matcher = load_atomic_matcher(self.atomic_matcher_path, self.lm, self.vocab, self.device,
                                                                 min_confidence=min_confidence)

    def attach_reading_extractor(
        self,
        path: str | Path,
        *,
        resolve_contradiction_beam: bool = False,
        constrain_subject_span: bool | None = None,
    ) -> None:
        """Load the learned reading extractor (extraction-only detachable LoRA); `read_document` then stores the
        facts it writes instead of the statistical / neural clause merge (memory entrance, 2026-12-05)."""
        from models.reading_extractor import load_reading_extractor

        self.reading_extractor_path = Path(path)
        self.reading_extractor = load_reading_extractor(
            self.reading_extractor_path,
            self.lm,
            self.vocab,
            self.device,
            constrain_subject_span=constrain_subject_span,
            resolve_contradiction_beam=bool(resolve_contradiction_beam),
        )

    def attach_morph_paradigms(self, path: str | Path) -> None:
        """Hand the unsupervised productive-ending table (`scripts/build_morph_paradigms.py`) to the thinking core:
        concepts whose names differ only by those endings become TENTATIVE_MORPH hypotheses (2026-12-05)."""
        self.morph_paradigms_path = Path(path)
        doc = json.loads(self.morph_paradigms_path.read_text(encoding="utf-8"))
        self.core.morph_suffixes = frozenset(str(x) for x in doc.get("suffixes", []) if str(x))

    def attach_speech_realizer(self, path: str | Path) -> None:
        """Load the detachable SpeechRealizer LoRA (`models.speech_realizer`)."""
        from models.speech_realizer import load_speech_realizer

        self.speech_realizer_path = Path(path)
        self.speech_realizer = load_speech_realizer(self.speech_realizer_path, self.lm, self.vocab, self.device)

    def attach_epistemic_calibrator(self, path: str | Path) -> None:
        """Load the compact structural EpistemicCalibrator (`models.epistemic_calibrator`)."""
        from models.epistemic_calibrator import EpistemicCalibrator

        self.epistemic_calibrator_path = Path(path)
        self.epistemic_calibrator = EpistemicCalibrator.load(self.epistemic_calibrator_path)

    def attach_epistemic_gate(self, path: str | Path) -> None:
        """Load trained Step 3A `epistemic_gate` weights into `self.metacog`."""
        self.epistemic_gate_path = Path(path)
        self.metacog.load_epistemic_gate_state(self.epistemic_gate_path)

    def _resolve_wh_subject_entity(self, subj_f: str) -> int | None:
        """Resolve an extracted WH subject to a single concept without substring-scan rescue."""
        s = (subj_f or "").strip()
        if not s or s == "-":
            return None
        return self.extractor._get_or_create_concept(s.lower()) if self.extractor._is_valid_concept_surface(s) else None

    def _wh_entity_and_name(self, subj_f: str) -> tuple[int | None, str | None]:
        """Resolve a WH subject to `(entity_id, canonical_concept_name)` so follow-up `@prev` stays aligned."""
        ent_id = self._resolve_wh_subject_entity(subj_f)
        if ent_id is None:
            return None, None
        reg = getattr(getattr(self, "core", None), "registry", None)
        cname = reg.concept_name(ent_id) if reg is not None and hasattr(reg, "concept_name") else None
        return ent_id, (cname or None)

    def _reading_fact_to_prop(
        self,
        f: dict,
        sent: str,
        *,
        s_idx: int,
        doc_id: str,
        speaker_id: int,
        turn_id: int = 0,
        utterance_id: int = 0,
        is_v4: bool = False,
        prev_entity_id: int | None = None,
        allow_desk_prev: bool = True,
    ) -> Proposition | None:
        ext = self.extractor
        act = str(f.get("act", "A")).strip() or "A"
        if act == "W":
            return None
        reg = getattr(getattr(self, "core", None), "registry", None)

        def _concept(surf: str) -> int | None:
            s_ = surf.strip()
            return ext._get_or_create_concept(s_.lower()) if s_ and ext._is_valid_concept_surface(s_) else None

        def _fallback_prev_eid() -> int | None:
            if prev_entity_id is not None:
                return prev_entity_id
            if allow_desk_prev and doc_id == "chat":
                return getattr(getattr(getattr(self, "core", None), "desk", None), "active_entity_id", None)
            return None

        def _resolve_prev_surf(raw_s: str) -> str:
            if raw_s != "@prev":
                return raw_s
            peid = _fallback_prev_eid()
            if peid is not None and reg is not None:
                return (reg.concept_name(peid) or "").strip()
            return ""

        if act == "C":
            cond_s = _resolve_prev_surf((f.get("condition_subject") or f.get("subject") or "").strip())
            cond_t = (f.get("condition_text") or f.get("object") or "").strip()
            if not cond_t:
                return None
            obs_t = cond_t
            pol = 1 if int(f.get("polarity", 1)) >= 0 else -1
            return Proposition(
                ACT_ASSERT,
                polarity=pol,
                speaker_id=speaker_id,
                turn_id=turn_id,
                doc_id=doc_id,
                raw_text=sent,
                sent_idx=s_idx,
                utterance_id=utterance_id,
                context_text=obs_t if is_v4 else sent,
                condition_subject=cond_s,
                condition_text=cond_t,
                is_condition_obs=True,
            )

        subj_s = str(f.get("subject", "")).strip()
        ent_id = _fallback_prev_eid() if subj_s == "@prev" else _concept(subj_s)
        if ent_id is None:
            return None
        sf = str(f.get("source_frame", "direct") or "direct").strip() or "direct"
        sa = ACT_ASK_YN if act == "Q" else (ACT_REVISE if (act == "R" or sf == "correction") else ACT_ASSERT)
        pol = 0 if sa == ACT_ASK_YN else (1 if int(f.get("polarity", 1)) > 0 else -1)
        if sa == ACT_REVISE and sf == "direct":
            sf = "correction"
        exp_u = bool(f.get("explicit_uncertain", False))
        cs = _resolve_prev_surf(str(f.get("condition_subject", "")).strip())
        ct = str(f.get("condition_text", "")).strip()
        ce = bool(f.get("condition_exclusive", False))

        if f.get("relation") == "is_a":
            raw_tgt = str(f.get("object", "")).strip()
            if not raw_tgt or raw_tgt == "@prev":
                return None
            tgt_id = _concept(raw_tgt)
            if tgt_id is None or tgt_id == ent_id:
                return None
            return Proposition(
                sa,
                entity_id=ent_id,
                element_id=REL_IS_A,
                polarity=pol,
                target_entity_id=tgt_id,
                speaker_id=speaker_id,
                turn_id=turn_id,
                doc_id=doc_id,
                raw_text=sent,
                sent_idx=s_idx,
                utterance_id=utterance_id,
                context_text=sent if is_v4 else "",
                source_frame=sf,
                explicit_uncertain=exp_u,
                condition_subject=cs,
                condition_text=ct,
                condition_exclusive=ce,
            )

        obj = str(f.get("object", "")).strip()
        if not obj:
            return None
        stem = ext.canonical_element_surface(obj)[0] or obj.lower()
        el_surf = obj
        el_id = ext._register_element_with_tokens(stem, el_surf, pol=1, raw_pred=obj)
        reg = getattr(getattr(self, "core", None), "registry", None)
        canon_subj = ((reg.concept_name(ent_id) if reg is not None else "") or subj_s.lower()).strip()
        if is_v4:
            ctx_t = f"{canon_subj} {obj}".strip()
            aff_ctx = sa != ACT_ASK_YN
        else:
            ctx_t = ""
            aff_ctx = False
        return Proposition(
            sa,
            entity_id=ent_id,
            element_id=el_id,
            polarity=pol,
            speaker_id=speaker_id,
            turn_id=turn_id,
            doc_id=doc_id,
            raw_text=sent,
            surface_element=el_surf,
            sent_idx=s_idx,
            utterance_id=utterance_id,
            context_text=ctx_t,
            source_frame=sf,
            condition_subject=cs,
            condition_text=ct,
            condition_exclusive=ce,
            explicit_uncertain=exp_u,
            affirmed_context=aff_ctx,
        )

    def _active_ltm_roster(
        self,
        extra_props: list[Proposition] | None = None,
        *,
        sent: str = "",
        prev: str = "",
    ) -> list[str]:
        """Collect active non-personality LTM entity names prioritized by context mention and recency."""
        core = getattr(self, "core", None)
        if core is None:
            return []
        ltm = getattr(core, "ltm", None)
        reg = getattr(core, "registry", None)
        if ltm is None or reg is None:
            return []
        eids: set[int] = set()
        latest_turn: dict[int, int] = {}
        for (eid, _), recs in ltm.claims.items():
            act_recs = [c for c in recs if (not c.superseded) and c.memory_layer != LAYER_PERSONALITY]
            if act_recs:
                eids.add(eid)
                max_tid = max(int(getattr(c, "turn_id", 0)) for c in act_recs)
                if max_tid > latest_turn.get(eid, -1):
                    latest_turn[eid] = max_tid
        for sub in list(eids):
            sub_tid = latest_turn.get(sub, 0)
            for par in ltm.is_a.get(sub, ()):
                eids.add(par)
                if sub_tid > latest_turn.get(par, -1):
                    latest_turn[par] = sub_tid
        extra_order: dict[int, int] = {}
        if extra_props:
            for idx_p, p in enumerate(extra_props):
                if p.entity_id is not None:
                    pid_e = int(p.entity_id)
                    eids.add(pid_e)
                    extra_order[pid_e] = idx_p + 1
                if p.target_entity_id is not None:
                    tid_e = int(p.target_entity_id)
                    eids.add(tid_e)
                    extra_order[tid_e] = idx_p + 1
        sent_l = sent.strip().casefold()
        prev_l = prev.strip().casefold()
        ranked: list[tuple[tuple[int, int, int, int, int], str]] = []
        seen: set[str] = set()
        for eid in sorted(eids, reverse=True):
            nm = (reg.concept_name(eid) or "").strip()
            if not nm or nm == "?" or nm.casefold() in seen:
                continue
            seen.add(nm.casefold())
            nm_l = nm.casefold()
            in_sent = 1 if (sent_l and nm_l in sent_l) else 0
            in_prev = 1 if (prev_l and nm_l in prev_l) else 0
            ex_rank = extra_order.get(eid, 0)
            t_rank = latest_turn.get(eid, 0)
            ranked.append(((in_sent, in_prev, ex_rank, t_rank, eid), nm))
        ranked.sort(key=lambda it: it[0], reverse=True)
        return [nm for _, nm in ranked]

    def _reading_props(
        self,
        text: str,
        *,
        doc_id: str,
        speaker_id: int,
        turn_id: int = 0,
        utterance_id: int = 0,
        prev_init: str = "",
    ) -> list[Proposition]:
        """Facts written by the reading extractor, one sentence at a time (previous sentence as context)."""
        from models.reading_extractor import resolve_prev_subjects

        assert self.reading_extractor is not None
        is_v4 = getattr(self.reading_extractor, "version", 3) >= 4
        wants_roster = bool(getattr(self.reading_extractor, "use_roster", False) or getattr(self.reading_extractor, "version", 3) == 5)
        props: list[Proposition] = []
        last_ent_id: int | None = None
        last_subj_str: str | None = None
        prev = prev_init.strip()
        for s_idx, sent in enumerate(_split_sentences_keep_punct(text) or [text.strip()]):
            raw_facts_out = (
                self.reading_extractor.extract(sent, prev, roster=self._active_ltm_roster(props, sent=sent, prev=prev))
                if wants_roster
                else self.reading_extractor.extract(sent, prev)
            )
            facts_out, last_subj_str = resolve_prev_subjects(raw_facts_out, last_subj_str)
            for f in facts_out:
                act_f = str(f.get("act", "A") or "A").strip() or "A"
                subj_f = str(f.get("subject", "") or "").strip()
                if act_f == "W":
                    if subj_f and subj_f not in ("-", "@prev"):
                        ent_rw, cname_rw = self._wh_entity_and_name(subj_f)
                        if ent_rw is not None:
                            last_ent_id = ent_rw
                            if cname_rw:
                                last_subj_str = cname_rw
                    continue
                pr = self._reading_fact_to_prop(
                    f,
                    sent,
                    s_idx=s_idx,
                    doc_id=doc_id,
                    speaker_id=speaker_id,
                    turn_id=turn_id,
                    utterance_id=utterance_id,
                    is_v4=is_v4,
                    prev_entity_id=last_ent_id,
                )
                if pr is not None:
                    props.append(pr)
                    if pr.entity_id is not None:
                        last_ent_id = pr.entity_id
            prev = sent
        return props

    def _align_props_with_jepa_ltm(self, props: list[Proposition]) -> list[Proposition]:
        """Snap paraphrased element expressions to matching LTM elements via `ConceptJEPA` when needed.

        Skipped when the atomic matcher is attached: a symmetric similarity cannot tell a paraphrase from an
        exclusive alternative (`哺乳類` / `爬虫類`), and the matcher judges paraphrases directionally instead.
        """
        if self.concept_jepa is None or self.core.knowledge.atomic_matcher is not None:
            return props
        negated_by_ent: dict[int, set[int]] = defaultdict(set)
        for p in props:
            if p.entity_id is not None and p.element_id is not None and p.element_id != REL_IS_A and p.polarity < 0:
                negated_by_ent[p.entity_id].add(p.element_id)
        out: list[Proposition] = []
        reg = self.core.registry
        for p in props:
            if p.entity_id is not None and p.element_id is not None and p.element_id != REL_IS_A:
                el_cur = reg.element_surface(p.element_id) or reg.element_name(p.element_id)
                skip_neg = negated_by_ent.get(p.entity_id, set()) if p.polarity > 0 else set()
                direct_claims = [
                    el_old
                    for (cid_old, el_old), recs in self.core.ltm.claims.items()
                    if cid_old == p.entity_id
                    and el_old != REL_IS_A
                    and el_old not in skip_neg
                    and any(not r.superseded for r in recs)
                ]
                ancestor_claims: list[int] = []
                if p.element_id not in direct_claims and el_cur:
                    # Also collect `is_a` ancestor predicates (BFS max depth 4) for inherited slot alignment
                    seen_anc = {p.entity_id}
                    bfs_q: list[tuple[int, int]] = [(p.entity_id, 0)]
                    anc_ids: list[int] = []
                    while bfs_q:
                        cur_cid, dep = bfs_q.pop(0)
                        if dep >= 4:
                            continue
                        for par_cid in self.core.ltm.is_a.get(cur_cid, ()):
                            if par_cid not in seen_anc:
                                seen_anc.add(par_cid)
                                anc_ids.append(par_cid)
                                bfs_q.append((par_cid, dep + 1))
                    if anc_ids:
                        anc_set = set(anc_ids)
                        direct_set = set(direct_claims)
                        ancestor_claims = [
                            el_old
                            for (cid_old, el_old), recs in self.core.ltm.claims.items()
                            if cid_old in anc_set
                            and el_old != REL_IS_A
                            and el_old not in skip_neg
                            and el_old not in direct_set
                            and any(not r.superseded for r in recs)
                        ]
                if p.element_id not in direct_claims and (direct_claims or ancestor_claims) and el_cur:
                    best_el = None
                    best_sim = 0.85
                    # Prefer direct entity claims first, then fall back to `is_a` ancestor claims
                    for cand_pool in (direct_claims, ancestor_claims):
                        for el_old in cand_pool:
                            old_s = reg.element_surface(el_old) or reg.element_name(el_old)
                            if old_s:
                                sim = self.concept_jepa.cosine_similarity_texts(el_cur, old_s, self.vocab, self.lm, self.device)
                                if sim > best_sim:
                                    best_sim = sim
                                    best_el = el_old
                        if best_el is not None:
                            break
                    if best_el is not None:
                        p = replace(p, element_id=best_el)
            out.append(p)
        return out

    @torch.no_grad()
    def compute_utterance_surprise(self, text: str) -> float:
        """Compute LM surprisal (mean token NLL) for Titans-style memory salience."""
        ids = self.vocab.encode(text.strip()) if text.strip() else []
        if len(ids) < 2:
            return 0.0
        ids = ids[: int(self.lm.ctx)]
        x = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)
        logits = self.lm.forward(x[:, :-1], thought_prefix=None).float()
        targets = x[:, 1:].reshape(-1)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets)
        return round(max(0.0, min(10.0, float(loss.item()))), 4)

    def unify_multilingual_aliases(self, *, threshold: float = 0.82) -> list[tuple[str, str, float]]:
        """Automatically discover & unify multilingual/orthographic aliases using our own ConceptJEPA/LM."""
        if self.concept_jepa is not None:
            def _emb(s: str) -> torch.Tensor:
                return self.concept_jepa.encode_surface(s, self.vocab, self.lm, self.device)
        else:
            @torch.no_grad()
            def _emb(s: str) -> torch.Tensor:
                ids = self.vocab.encode(s.strip()) if s.strip() else []
                if not ids:
                    return torch.zeros(self.lm.d_model, device=self.device)
                x = torch.tensor(ids[: int(self.lm.ctx)], dtype=torch.long, device=self.device).unsqueeze(0)
                return self.lm.encode_hidden(x).mean(dim=1).squeeze(0).float()

        return self.core.registry.auto_unify_aliases(self.core.ltm, _emb, threshold=threshold)

    def respond(
        self,
        user_text: str,
        *,
        override_thought: ThoughtBox | None = None,
        n_candidates: int = 4,
        temperature: float = 0.55,
        max_new_tokens: int = 96,
        history_dropout: bool = False,
        fast_greedy: bool = False,
    ) -> tuple[str, ThoughtBox]:
        self.turn_seq += 1
        self.history_turns.append((0, user_text.strip()))

        props = self._extract_turn_props_with_mode(
            user_text,
            speaker_id=0,
            turn_id=self.turn_seq,
            doc_id="chat",
        )
        _attach_sentence_context(props, user_text)
        if any(p.speech_act == ACT_ASSERT for p in props):
            surp = self.compute_utterance_surprise(user_text)
            for p in props:
                p.surprise_score = surp
        step_tbs: list[ThoughtBox] = [self.core.step(p, controller=self.metacog) for p in props]
        tb, tb_explicit_entity, focus_active_tbs = select_turn_focus_tbs(props, step_tbs, user_text=user_text)
        if tb is None:
            tb = ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0)
        if override_thought is not None:
            merged_ent_id = override_thought.entity_id if override_thought.entity_id is not None else tb.entity_id
            merged_el_id = override_thought.element_id if override_thought.element_id is not None else tb.element_id
            merged_surf = override_thought.surface_element or tb.surface_element
            if override_thought.unknown_kind:
                merged_unk = override_thought.unknown_kind
            elif override_thought.epistemic_state == STATE_UNKNOWN:
                merged_unk = tb.unknown_kind or ("missing_property" if merged_el_id is not None else "")
            else:
                merged_unk = ""
            tb = replace(
                override_thought,
                entity_id=merged_ent_id,
                element_id=merged_el_id,
                answer_entity_id=(
                    override_thought.answer_entity_id
                    if override_thought.answer_entity_id is not None
                    else tb.answer_entity_id
                ),
                surface_element=merged_surf,
                unknown_kind=merged_unk,
            )

        if self.epistemic_calibrator is not None:
            from models.epistemic_calibrator import EPISTEMIC_CALIBRATOR_STATES, apply_calibrator

            if int(tb.epistemic_state) in EPISTEMIC_CALIBRATOR_STATES or int(tb.epistemic_state) == STATE_ACCEPT:
                if tb.raw_epistemic_confidence is None:
                    tb.raw_epistemic_confidence = float(tb.confidence)
                tb.confidence = float(apply_calibrator(self.epistemic_calibrator, tb))

        if self._should_use_speech_realizer(tb):
            sr_q = _select_speech_question(user_text, props, step_tbs, tb)
            reply = self.speech_realizer.generate(sr_q, tb, registry=self.core.registry)
            if reply:
                self.history_turns.append((1, reply))
                self._record_assistant_inquiry_state(tb, reply)
                if not self.core.desk.pending_conflict:
                    self.core.consolidate_memory(min_confirmations=2)
                return reply, tb

        is_desk_mode = bool(getattr(self.embedder, "desk_mode", False))
        if is_desk_mode:
            active_tbs = ([tb] if tb.has_desk_evidence() else []) if override_thought is not None else focus_active_tbs
            desk_active_flag = bool(active_tbs)
            prefix_tb = active_tbs[-1] if active_tbs else ThoughtBox(
                speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0
            )
            surface_hint = ""
            if active_tbs:
                ev_parts: list[str] = []
                seen_ev: set[str] = set()
                for t_act in active_tbs:
                    for cid in (t_act.entity_id, t_act.answer_entity_id, t_act.candidate_concept_id):
                        if cid is not None:
                            nm = self.core.registry.concept_name(cid)
                            if nm and nm != "?" and nm not in seen_ev:
                                seen_ev.add(nm)
                                ev_parts.append(nm)
                    if t_act.element_id is not None and t_act.element_id != REL_IS_A:
                        el_cands_ev = (
                            (self.core.registry.element_surface(t_act.element_id),)
                            if t_act.rule_id in ("content_specifier_mismatch", "functional_relation_conflict")
                            else (t_act.surface_element, self.core.registry.element_surface(t_act.element_id))
                        )
                        for enm in el_cands_ev:
                            if enm and enm not in ("?", "IS_A") and enm not in seen_ev:
                                seen_ev.add(enm)
                                ev_parts.append(enm)
                surface_hint = f"{user_text.strip()} {' '.join(ev_parts)}".strip() if ev_parts else user_text.strip()
            prefix = self._thought_prefix_from_tbs(active_tbs, surface_hint=surface_hint)
        else:
            grounded_unk = (tb.epistemic_state == STATE_UNKNOWN) and self._is_grounded_unknown(
                tb, override_thought, current_turn_id=self.turn_seq, explicit_entity=tb_explicit_entity
            )
            if tb.epistemic_state == STATE_UNKNOWN and not grounded_unk:
                prefix_tb = ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0)
            else:
                prefix_tb = tb
            desk_active_flag = prefix_tb.epistemic_state in (
                STATE_KNOWN, STATE_DERIVED, STATE_UNKNOWN, STATE_CONTRADICTORY, STATE_REVISED
            )

            surface_hint = user_text.strip()
            if desk_active_flag:
                ev_parts = []
                for cid in (prefix_tb.entity_id, prefix_tb.answer_entity_id, prefix_tb.candidate_concept_id):
                    if cid is not None:
                        nm = self.core.registry.concept_name(cid)
                        if nm and nm != "?":
                            ev_parts.append(nm)
                if prefix_tb.element_id is not None and prefix_tb.element_id != REL_IS_A:
                    el_cands_ev2 = (
                        (self.core.registry.element_surface(prefix_tb.element_id),)
                        if prefix_tb.rule_id in ("content_specifier_mismatch", "functional_relation_conflict")
                        else (prefix_tb.surface_element, self.core.registry.element_surface(prefix_tb.element_id))
                    )
                    for enm in el_cands_ev2:
                        if enm and enm not in ("?", "IS_A") and enm not in ev_parts:
                            ev_parts.append(enm)
                if ev_parts:
                    surface_hint = f"{surface_hint} {' '.join(ev_parts)}".strip()
            prefix = self._thought_prefix(prefix_tb, surface_hint=surface_hint)
        opp_prefix: torch.Tensor | None = None
        if (
            (not is_desk_mode or desk_active_flag)
            and prefix_tb.speech_act == ACT_ASK_YN
            and prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED)
            and prefix_tb.polarity in (-1, 1)
            and not (prefix_tb.rule_id in ("content_specifier_mismatch", "functional_relation_conflict") and prefix_tb.polarity < 0)
        ):
            opp_tb = replace(prefix_tb, polarity=-prefix_tb.polarity)
            opp_prefix = (
                self._thought_prefix_from_tbs([opp_tb], surface_hint=surface_hint)
                if is_desk_mode
                else self._thought_prefix(opp_tb, surface_hint=surface_hint)
            )
        prompt_ids = self._encode_prompt(history_dropout=history_dropout)

        stop_ids = {
            self.vocab.stoi[t]
            for t in (TURN_A, TURN_B, DOC_SEP)
            if t in self.vocab.stoi
        }
        stop_ids.update(self.vocab.encode("\n"))
        if _is_subword_tokenizer(self.vocab):
            stop_ids.update(
                i for i, b in enumerate(self.vocab.token_bytes) if i >= self.vocab.n_special and b == b"\n"
            )
        else:
            if "\n" in self.vocab.stoi:
                stop_ids.add(self.vocab.stoi["\n"])
            if "\\n" in self.vocab.stoi:
                stop_ids.add(self.vocab.stoi["\\n"])

        if fast_greedy:
            out_ids = self.lm.generate(
                prompt_ids,
                self.device,
                max_new_tokens=max_new_tokens,
                thought_prefix=prefix,
                temperature=0.0,
                repetition_penalty=1.18,
                no_repeat_ngram_size=4,
                stop_ids=stop_ids,
                no_immediate_repeat_ids=self._long_tok_ids,
                whitespace_ids=self._ws_tok_ids,
            )
            reply = self.vocab.decode(out_ids).split("\n", 1)[0].strip()
            if reply:
                self.history_turns.append((1, reply))
            self._record_assistant_inquiry_state(tb, reply)
            return reply, tb

        recent_assistant_texts = [t for sp, t in self.history_turns if sp == 1][-5:]
        recent_3grams: set[tuple[str, ...]] = set()
        recent_sub4: set[tuple[str, ...]] = set()
        for prev_a in recent_assistant_texts:
            prev_u = segment_units(prev_a, None)
            if len(prev_u) >= 3:
                recent_3grams.update(tuple(prev_u[i:i + 3]) for i in range(len(prev_u) - 2))
            if _is_subword_tokenizer(self.vocab):
                prev_su = segment_units(prev_a, self.vocab)
                if len(prev_su) >= 4:
                    recent_sub4.update(tuple(prev_su[i:i + 4]) for i in range(len(prev_su) - 3))

        if max(1, n_candidates) == 1:
            temps = [0.0]
        elif n_candidates == 2:
            temps = [0.0, min(max(temperature, 0.38), 0.45)]
        else:
            temps = [0.0, min(max(temperature, 0.30), 0.35), min(max(temperature, 0.42), 0.48), min(max(temperature, 0.52), 0.56)]

        if is_desk_mode:
            use_mmi = (not desk_active_flag) and not history_dropout
        else:
            use_mmi = prefix_tb.epistemic_state in (STATE_SOCIAL, STATE_ACCEPT) and not history_dropout
        has_q_turn = any(q for _, q in self.extractor._split_clauses_with_punct(user_text)) or any(
            p.speech_act in (ACT_ASK_YN, ACT_ASK_WH) for p in props
        )
        uncond_prompt_ids = [self.vocab.stoi[TURN_B]] if TURN_B in self.vocab.stoi else []
        sent_terms_u = self.lang_stats.sentence_terminators_set() or None
        user_sents_punct = _split_sentences_keep_punct(user_text.strip(), sent_terms_u)
        has_multi_sent_q = (
            len(user_sents_punct) >= 2
            and not history_dropout
            and (
                self.lang_stats.ends_with_question(user_sents_punct[-1])
                or (props and props[-1].speech_act in (ACT_ASK_YN, ACT_ASK_WH))
            )
        )
        if has_multi_sent_q:
            q_focus_txt_raw = user_sents_punct[-1].strip()
            q_focus_ctx_ids: list[int] | None = self._encode_turns_slice(
                self.history_turns[:-1] + [(0, q_focus_txt_raw)], history_dropout=False
            )
        else:
            q_focus_txt_raw = user_text.strip()
            q_focus_ctx_ids = None

        q_single_clause = q_focus_txt_raw
        if has_q_turn and q_focus_txt_raw:
            clauses_last = self.extractor._split_clauses_with_punct(q_focus_txt_raw)
            if (
                len(clauses_last) >= 2
                and clauses_last[-1][1]
                and len(self.extractor._content_tokens_for_registry(clauses_last[-1][0])) >= 1
            ):
                tail_c = clauses_last[-1][0].strip()
                q_focus_rs = q_focus_txt_raw.rstrip()
                if q_focus_rs and self.lang_stats.is_question_terminator(q_focus_rs[-1]):
                    tail_c += q_focus_rs[-1]
                elif self.lang_stats.question_terminators:
                    q_cands = self.lang_stats.question_terminators
                    tail_wide = any(unicodedata.east_asian_width(c) in ("W", "F") for c in tail_c)
                    tail_c += next(
                        (qt for qt in q_cands if any(unicodedata.east_asian_width(qc) in ("W", "F") for qc in qt) == tail_wide),
                        q_cands[0],
                    )
                q_single_clause = tail_c
        q_focus_single_ids = self._encode_turns_slice([(0, q_single_clause)], history_dropout=False)
        user_ctoks = set(self.extractor._content_tokens_for_registry(user_text))
        q_focus_ctok_seq = list(self.extractor._content_tokens_for_registry(q_focus_txt_raw))
        q_focus_ctoks = set(q_focus_ctok_seq)
        stale_asst_toks: set[str] = set()
        for prev_old_a in recent_assistant_texts[:-1]:
            for st_tok in self.extractor._content_tokens_for_registry(prev_old_a):
                if not any(self.core.ltm._token_match_pair(st_tok, ut) for ut in user_ctoks):
                    stale_asst_toks.add(st_tok)

        stale_prompt_ids: list[int] | None = (
            self._encode_turns_slice(self.history_turns[:-1], history_dropout=False)
            if (use_mmi and len(self.history_turns) >= 3)
            else None
        )
        desk_focus_prompt_ids: list[int] | None = None
        has_silent_doc_claims = (
            any(
                not r.superseded and r.doc_id != "chat"
                for recs in self.core.ltm.claims.values()
                for r in recs
            )
            or any(
                not r_i.superseded and r_i.doc_id != "chat"
                for r_i in self.core.ltm.is_a_claims.values()
            )
        )
        has_chat_evidence = bool(prefix_tb.evidence_turns) and ("chat" in prefix_tb.evidence_docs)
        is_clean_unk_yn = (
            tb.epistemic_state == STATE_UNKNOWN
            and tb.speech_act == ACT_ASK_YN
            and tb_explicit_entity
            and has_silent_doc_claims
            and not has_chat_evidence
        )
        has_prior_ent_claim = tb.entity_id is not None and (
            any(
                not r.superseded and (r.doc_id != "chat" or r.turn_id < self.turn_seq)
                for (ek, _), recs in self.core.ltm.claims.items()
                if ek == tb.entity_id
                for r in recs
            )
            or any(
                not r_i.superseded and (r_i.doc_id != "chat" or r_i.turn_id < self.turn_seq)
                for (sub_k, _), r_i in self.core.ltm.is_a_claims.items()
                if sub_k == tb.entity_id
            )
        )
        is_novel_unk_entity_q = (
            tb.epistemic_state == STATE_UNKNOWN
            and tb.speech_act in (ACT_ASK_YN, ACT_ASK_WH)
            and tb_explicit_entity
            and tb.entity_id is not None
            and not has_prior_ent_claim
            and bool(self.core.ltm.is_a_claims)
        )
        if (
            (desk_active_flag or is_clean_unk_yn or is_novel_unk_entity_q)
            and not history_dropout
            and not has_chat_evidence
            and len(self.history_turns) >= 2
        ):
            desk_focus_prompt_ids = self._encode_prompt(history_dropout=True)

        in_ctx_empty_prefix: torch.Tensor | None = None
        use_in_ctx_cand = (
            desk_active_flag
            and not history_dropout
            and has_chat_evidence
            and not prefix_tb.loop_chain_elements
            and not (prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED) and prefix_tb.polarity < 0)
            and not (prefix_tb.speech_act == ACT_ASK_WH and prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED))
            and len(self.history_turns) >= 2
        )
        if use_in_ctx_cand and is_desk_mode:
            in_ctx_empty_prefix = self._thought_prefix_from_tbs([], surface_hint="")

        cands: list[tuple[float, str]] = []
        seen_cand_txts: set[str] = set()
        best_cmi_q = -999.0
        use_ptr = bool(self.lm.use_pointer_copy)
        ws_copy_ids: list[int] = (
            build_workspace_copy_ids(
                prefix_tb,
                self.core.registry,
                self.vocab,
                stop_ids=stop_ids,
                ws_tok_ids=self._ws_tok_ids,
            )
            if (use_ptr and desk_active_flag)
            else []
        )
        self.last_copy_ids_count = len(ws_copy_ids)
        last_cand_gate: float | None = 0.0 if use_ptr else None

        def _is_substantive_clause(clause_txt: str) -> bool:
            ck_c = _canon_key(clause_txt)
            if not ck_c or ck_c in self.lang_stats.social_prototypes:
                return False
            return len(self.extractor._content_tokens_for_registry(clause_txt)) >= 2

        def _score_candidate(
            cand_ids: list[int],
            txt: str,
            *,
            prompt_override: list[int] | None = None,
            prefix_override: torch.Tensor | None = None,
            use_none_prefix: bool = False,
            disable_copy: bool = False,
            natural_stop: bool = True,
        ) -> float:
            nonlocal best_cmi_q
            eval_pref = None if use_none_prefix else (prefix_override if prefix_override is not None else prefix)
            eval_copy = None if (not use_ptr or use_none_prefix or disable_copy or not ws_copy_ids) else ws_copy_ids
            copy_kw = {"copy_ids": eval_copy} if eval_copy else {}
            cond_score, min_tok_lp = self.lm.score_continuation_with_min(
                prompt_ids, cand_ids, self.device, thought_prefix=eval_pref, **copy_kw
            )
            if "score_continuation" in self.lm.__dict__:
                cond_score = self.lm.score_continuation(
                    prompt_ids, cand_ids, self.device, thought_prefix=eval_pref, **copy_kw
                )
            if desk_focus_prompt_ids is not None and prompt_override is desk_focus_prompt_ids:
                df_score = self.lm.score_continuation(
                    desk_focus_prompt_ids, cand_ids, self.device, thought_prefix=eval_pref, **copy_kw
                )
                base_ll = 0.45 * cond_score + 0.55 * df_score
            elif q_focus_ctx_ids is not None:
                q_ctx_score = self.lm.score_continuation(
                    q_focus_ctx_ids, cand_ids, self.device, thought_prefix=eval_pref, **copy_kw
                )
                base_ll = 0.68 * cond_score + 0.32 * q_ctx_score
            else:
                base_ll = cond_score
            score = base_ll
            cand_ctok_seq = list(self.extractor._content_tokens_for_registry(txt))
            cand_ctoks_cur = set(cand_ctok_seq)
            if use_mmi:
                cmi_q = 0.0
                uncond_score = -9.0
                has_cmi_q = False
                if uncond_prompt_ids and q_focus_single_ids:
                    q_single_score = self.lm.score_continuation(q_focus_single_ids, cand_ids, self.device, thought_prefix=None)
                    uncond_score = self.lm.score_continuation(uncond_prompt_ids, cand_ids, self.device, thought_prefix=None)
                    cmi_q = q_single_score - max(uncond_score, -3.8)
                    has_cmi_q = True
                    if cmi_q > best_cmi_q:
                        best_cmi_q = cmi_q
                cmi_turn = cmi_q
                has_cmi_turn = False
                if stale_prompt_ids:
                    stale_score = self.lm.score_continuation(stale_prompt_ids, cand_ids, self.device, thought_prefix=prefix)
                    cmi_turn = cond_score - max(stale_score, -3.8)
                    has_cmi_turn = True
                if has_cmi_q:
                    cmi_w = 0.30 if has_q_turn else 0.16
                    score += cmi_w * max(-1.2, min(1.5, cmi_q))
                    if cmi_q < -0.15:
                        score -= 0.35 if has_q_turn else 0.20
                if has_cmi_q:
                    has_u_overlap = bool(
                        cand_ctoks_cur
                        and user_ctoks
                        and any(self.core.ltm._token_match_pair(ct, ut) for ct in cand_ctoks_cur for ut in user_ctoks)
                    )
                    if (
                        (not desk_active_flag)
                        and uncond_score <= -2.40
                        and has_u_overlap
                        and self._unit_overlap(txt, user_text, self.vocab) < 0.55
                    ):
                        score += 0.35
                    if (
                        uncond_score > -1.65
                        and cmi_q < 0.05
                        and (not has_cmi_turn or cmi_turn < 0.15)
                        and len(user_ctoks) >= 2
                        and (not has_u_overlap)
                    ):
                        score -= 1.35
                    elif (
                        (not desk_active_flag)
                        and uncond_score > -2.50
                        and len(cand_ctoks_cur) <= 1
                        and len(user_ctoks) >= 2
                        and (not has_u_overlap)
                        and (not has_cmi_turn or cmi_turn <= 0.20)
                    ):
                        score -= 0.95
                if (
                    has_cmi_q
                    and has_q_turn
                    and not desk_active_flag
                    and len(q_focus_ctoks) >= 2
                    and uncond_score > -2.50
                    and cmi_q <= 0.05
                    and len(cand_ctoks_cur) <= 2
                ):
                    _, cand_pol_vac = self.extractor.canonical_element_stem(txt)
                    if cand_pol_vac >= 0:
                        score -= 1.80
                if has_cmi_q and has_cmi_turn and cmi_q < -0.28 and cmi_turn <= 0.06:
                    score -= 1.10
                if has_cmi_q and cmi_q < -0.22 and (not has_cmi_turn or cmi_turn <= 0.10):
                    cand_ctoks = set(self.extractor._content_tokens_for_registry(txt))
                    if (
                        (not _is_substantive_clause(txt) or len(cand_ctoks) <= 2)
                        and _is_substantive_clause(user_text)
                        and not any(self.core.ltm._token_match_pair(ct, ut) for ct in cand_ctoks for ut in user_ctoks)
                    ):
                        score -= 0.95
                if has_cmi_turn:
                    if has_q_turn and has_cmi_q and cmi_q >= -0.05:
                        score += 0.25 * max(-0.6, min(0.8, cmi_turn))
                    elif not has_q_turn:
                        score += 0.20 * min(0.0, cmi_turn + 0.15)
                if (
                    has_q_turn
                    and not desk_active_flag
                    and len(q_focus_ctoks) >= 2
                    and stale_asst_toks
                    and cand_ctoks_cur
                ):
                    _, cand_sent_pol = self.extractor.canonical_element_stem(txt)
                    if (
                        cand_sent_pol >= 0
                        and not any(self.core.ltm._token_match_pair(ct, qt) for ct in cand_ctoks_cur for qt in q_focus_ctoks)
                        and any(self.core.ltm._token_match_pair(ct, st) for ct in cand_ctoks_cur for st in stale_asst_toks)
                    ):
                        score -= 1.65
            lp_thresh = -5.2 if desk_active_flag else -4.65
            if min_tok_lp < lp_thresh:
                score -= min(1.8, 0.42 * (lp_thresh - min_tok_lp))
            score -= self._intra_turn_repetition_penalty(txt)
            if natural_stop:
                score += 0.25
            ck_txt = _canon_key(txt)
            if ck_txt == _canon_key(user_text) or self._unit_overlap(txt, user_text, self.vocab) >= 0.90:
                score -= 2.5
            max_contig_q = 0
            if has_q_turn and cand_ctok_seq and len(q_focus_ctok_seq) >= 4:
                prev_dp = [0] * len(q_focus_ctok_seq)
                for ct_s in cand_ctok_seq:
                    cur_dp = [0] * len(q_focus_ctok_seq)
                    for qi, qt_s in enumerate(q_focus_ctok_seq):
                        if ct_s == qt_s or self.core.ltm._token_match_pair(ct_s, qt_s):
                            run_v = (prev_dp[qi - 1] + 1) if qi > 0 else 1
                            cur_dp[qi] = run_v
                            if run_v > max_contig_q:
                                max_contig_q = run_v
                    prev_dp = cur_dp
                if max_contig_q >= 4:
                    score -= 1.5
            if (
                has_q_turn
                and self.lang_stats.ends_with_question(txt)
                and (max_contig_q >= 4 or self._unit_overlap(txt, q_focus_txt_raw, self.vocab) >= 0.60)
            ):
                score -= 3.5
            for prev_a in recent_assistant_texts:
                ck_prev = _canon_key(prev_a)
                if ck_txt == ck_prev:
                    score -= 5.0
                elif min(len(ck_txt), len(ck_prev)) >= 4 and (ck_txt in ck_prev or ck_prev in ck_txt):
                    score -= 2.5
                elif self._unit_overlap(txt, prev_a, None) >= 0.55 or self._unit_overlap(txt, prev_a, self.vocab) >= 0.55:
                    score -= 2.2
            if recent_3grams:
                cand_u = segment_units(txt, None)
                if len(cand_u) >= 3:
                    n_shared = sum(1 for i in range(len(cand_u) - 2) if tuple(cand_u[i:i + 3]) in recent_3grams)
                    if n_shared > 0:
                        score -= min(2.0, 0.75 * n_shared)
            if recent_sub4 and _is_subword_tokenizer(self.vocab):
                cand_su = segment_units(txt, self.vocab)
                if len(cand_su) >= 4:
                    n_sub_shared = sum(1 for i in range(len(cand_su) - 3) if tuple(cand_su[i:i + 4]) in recent_sub4)
                    if n_sub_shared > 0:
                        score -= min(2.0, 0.65 * n_sub_shared)
            if len(cand_ids) < 3 and recent_assistant_texts and len(self.vocab.encode(recent_assistant_texts[-1])) < 6:
                score -= 0.4
            if (
                has_q_turn
                and len(cand_ids) <= 4
                and len(self.vocab.encode(user_text)) >= 10
                and len(self.extractor._content_tokens_for_registry(txt)) == 0
            ):
                score -= 0.75
            elif (
                has_q_turn
                and not desk_active_flag
                and len(cand_ids) <= 3
                and len(cand_ctoks_cur) <= 1
                and len(self.vocab.encode(user_text)) >= 15
            ):
                score -= 0.85
            _, gen_pol = self.extractor.canonical_element_stem(txt)
            if (
                (not is_desk_mode or desk_active_flag)
                and prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED)
                and prefix_tb.polarity != 0
                and not (prefix_tb.rule_id in ("content_specifier_mismatch", "functional_relation_conflict") and prefix_tb.polarity < 0)
            ):
                if gen_pol == prefix_tb.polarity:
                    score += 1.0
                elif prefix_tb.polarity < 0 and gen_pol > 0:
                    score -= 0.8
                else:
                    score -= 0.5
            if opp_prefix is not None:
                opp_score = self.lm.score_continuation(prompt_ids, cand_ids, self.device, thought_prefix=opp_prefix)
                score += max(-2.2, min(1.0, 1.4 * (cond_score - opp_score)))
            align_tb = tb if is_clean_unk_yn else prefix_tb
            score += self._thought_content_alignment_bonus(
                txt, align_tb, user_text=user_text, allow_unk_alignment=is_clean_unk_yn
            )
            score += self._self_verification_penalty(
                txt, tb, has_desk_evidence=desk_active_flag, user_text=user_text
            )
            return score

        def _generate_and_score(
            temp: float,
            rep_pen: float,
            prompt_override: list[int] | None = None,
            *,
            prefix_override: torch.Tensor | None = None,
            use_none_prefix: bool = False,
            disable_copy: bool = False,
            slot_copy_ids: set[int] | None = None,
            slot_copy_bias: float = 0.0,
            slot_copy_groups: list[list[list[int]]] | None = None,
        ) -> None:
            nonlocal last_cand_gate
            active_prompt = prompt_override if prompt_override is not None else prompt_ids
            active_pref = None if use_none_prefix else (prefix_override if prefix_override is not None else prefix)
            if use_ptr:
                active_copy = None if (use_none_prefix or disable_copy or not ws_copy_ids) else ws_copy_ids
                extra_gen_kw: dict = {"copy_ids": active_copy} if active_copy else {}
            elif slot_copy_groups and slot_copy_bias > 0.0:
                extra_gen_kw = {"slot_copy_groups": slot_copy_groups, "slot_copy_bias": slot_copy_bias}
            elif slot_copy_ids and slot_copy_bias > 0.0:
                extra_gen_kw = {"slot_copy_ids": slot_copy_ids, "slot_copy_bias": slot_copy_bias}
            else:
                extra_gen_kw = {}
            out_ids = self.lm.generate(
                active_prompt,
                self.device,
                max_new_tokens=max_new_tokens,
                thought_prefix=active_pref,
                temperature=temp,
                top_p=0.95 if temp >= 0.65 else 0.85,
                min_p=0.02 if temp >= 0.65 else (0.08 if temp > 0.0 else 0.0),
                repetition_penalty=rep_pen,
                no_repeat_ngram_size=4,
                stop_ids=stop_ids,
                no_immediate_repeat_ids=self._long_tok_ids,
                whitespace_ids=self._ws_tok_ids,
                **extra_gen_kw,
            )
            if use_ptr and not use_none_prefix and not disable_copy:
                g_val = getattr(self.lm, "last_copy_gate_mean", None)
                if g_val is not None:
                    last_cand_gate = float(g_val)
            txt = self.vocab.decode(out_ids).split("\n", 1)[0].strip()
            if not txt:
                return
            score = _score_candidate(
                out_ids,
                txt,
                prompt_override=prompt_override,
                prefix_override=prefix_override,
                use_none_prefix=use_none_prefix,
                disable_copy=disable_copy,
                natural_stop=(len(out_ids) < max_new_tokens),
            )
            if use_mmi or (desk_active_flag and not prefix_tb.loop_chain_elements):
                sents = _split_sentences_keep_punct(txt)
                if len(sents) >= 2:
                    k_sub = 1 if _is_substantive_clause(sents[0]) else (
                        2 if len(sents) >= 3 and _is_substantive_clause(" ".join(sents[:2])) else 0
                    )
                    split_k = k_sub if k_sub > 0 else 1
                    sep = " " if _has_latin_or_spaced_words(txt) else ""
                    s_head = sep.join(s.strip() for s in sents[:split_k]).strip()
                    s_tail = sep.join(s.strip() for s in sents[split_k:]).strip()
                    head_body_ids = self.vocab.encode((s_head + sep) if sep else s_head)
                    head_ids = self.vocab.encode(s_head + "\n")
                    tail_ids = self.vocab.encode(s_tail + "\n")
                    if head_body_ids and head_ids and tail_ids:
                        eval_pref_tr = None if use_none_prefix else (prefix_override if prefix_override is not None else prefix)
                        tr_copy_kw = (
                            {"copy_ids": ws_copy_ids}
                            if (use_ptr and not use_none_prefix and not disable_copy and ws_copy_ids)
                            else {}
                        )
                        ll_head = self.lm.score_continuation(
                            prompt_ids, head_ids, self.device, thought_prefix=eval_pref_tr, **tr_copy_kw
                        )
                        ll_tail_cond = self.lm.score_continuation(
                            prompt_ids + head_body_ids, tail_ids, self.device, thought_prefix=eval_pref_tr, **tr_copy_kw
                        )
                        tail_cmi_q = 0.20
                        if uncond_prompt_ids and q_focus_single_ids:
                            ll_tail_q = self.lm.score_continuation(
                                q_focus_single_ids + head_body_ids, tail_ids, self.device, thought_prefix=None
                            )
                            ll_tail_u = self.lm.score_continuation(
                                uncond_prompt_ids + head_body_ids, tail_ids, self.device, thought_prefix=None
                            )
                            tail_cmi_q = ll_tail_q - max(ll_tail_u, -3.8)
                        ck_tail = _canon_key(s_tail)
                        tail_disc_shift = any(
                            ck_tail.startswith(d_op.lower())
                            for d_op in self.lang_stats.discourse_openers if len(d_op) >= 2
                        )
                        tail_low_info = tail_disc_shift or tail_cmi_q < 0.05 or ll_tail_cond < ll_head - 0.35
                        if tail_disc_shift:
                            score -= 1.30
                        elif tail_low_info:
                            score -= 0.50 if k_sub == 0 else 0.45
                        can_emit_s1 = (
                            k_sub > 0
                            or (
                                tail_low_info
                                and _canon_key(s_head) not in self.lang_stats.social_prototypes
                                and len(self.extractor._content_tokens_for_registry(s_head)) >= 1
                            )
                            or (
                                (not has_q_turn)
                                and tail_disc_shift
                                and len(_canon_key(s_head)) >= 3
                            )
                        )
                        if can_emit_s1 and s_head not in seen_cand_txts:
                            seen_cand_txts.add(s_head)
                            score_head = _score_candidate(
                                head_ids,
                                s_head,
                                prompt_override=prompt_override,
                                prefix_override=prefix_override,
                                use_none_prefix=use_none_prefix,
                                disable_copy=disable_copy,
                                natural_stop=True,
                            )
                            score_head += 0.36 if tail_low_info else 0.24
                            cands.append((score_head, s_head))
            if txt not in seen_cand_txts:
                seen_cand_txts.add(txt)
                cands.append((score, txt))

        el_copy_ids: set[int] = set()
        el_copy_groups: list[list[list[int]]] = []
        el_copy_bias_val = 0.0 if use_ptr else 2.4
        is_spec_neg_copy = (
            prefix_tb.rule_id in ("content_specifier_mismatch", "functional_relation_conflict")
            and prefix_tb.polarity < 0
            and has_chat_evidence
        )
        if (
            (not use_ptr)
            and desk_active_flag
            and prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY)
            and (
                (prefix_tb.polarity > 0 and (
                    (not has_chat_evidence)
                    or prefix_tb.speech_act == ACT_ASK_WH
                    or prefix_tb.epistemic_state == STATE_CONTRADICTORY
                ))
                or is_spec_neg_copy
            )
            and not prefix_tb.loop_chain_elements
        ):
            _, desk_el_str = _resolve_thought_slot_strings(prefix_tb, self.core.registry)
            if is_spec_neg_copy and prefix_tb.element_id is not None and prefix_tb.element_id != REL_IS_A:
                true_ltm_surf = self.core.registry.element_surface(prefix_tb.element_id) or ""
                if true_ltm_surf and true_ltm_surf not in ("?", "IS_A"):
                    desk_el_str = true_ltm_surf
            if desk_el_str:
                el_ctoks = self.extractor._content_tokens_for_registry(desk_el_str)
                el_spaced = _has_latin_or_spaced_words(desk_el_str)
                desk_words = [w for w in desk_el_str.split() if w]

                def _valid_copy_seq(rv_str: str) -> list[int]:
                    seq = [
                        tid for tid in self.vocab.encode(rv_str)
                        if tid not in stop_ids and tid not in self._ws_tok_ids
                    ]
                    if not seq:
                        return []
                    decs = [self.vocab.decode([tid]).strip() for tid in seq]
                    if len(seq) == 1:
                        d0 = decs[0]
                        if d0 and (
                            len(d0) >= 2
                            or any(unicodedata.numeric(ch, None) is not None for ch in d0)
                            or bool(self.extractor._content_tokens_for_registry(d0))
                        ):
                            return seq
                        return []
                    if any(
                        len(d) >= 2 or any(unicodedata.numeric(ch, None) is not None for ch in d)
                        for d in decs if d
                    ):
                        return seq
                    return []

                if has_chat_evidence:
                    raw_el_strs = [
                        t for t in el_ctoks
                        if not any(self.core.ltm._token_match_pair(t, ut) for ut in user_ctoks)
                    ]
                    if prefix_tb.answer_entity_id is not None:
                        ans_nm = self.core.registry.concept_name(prefix_tb.answer_entity_id)
                        if ans_nm and ans_nm != "?" and not any(self.core.ltm._token_match_pair(ans_nm, ut) for ut in user_ctoks):
                            raw_el_strs.insert(0, ans_nm)
                    if len(raw_el_strs) >= 3:
                        raw_el_strs = raw_el_strs[:2]
                    for ct in dict.fromkeys(s for s in raw_el_strs if s):
                        alt_seqs: list[list[int]] = []
                        for rv in ([ct, " " + ct] if el_spaced else [ct]):
                            sq = _valid_copy_seq(rv)
                            if sq and sq not in alt_seqs:
                                alt_seqs.append(sq)
                        for w in desk_words:
                            if w != ct and self.core.ltm._token_match_pair(w, ct):
                                for wv in ([w, " " + w] if _has_latin_or_spaced_words(w) else [w]):
                                    sq = _valid_copy_seq(wv)
                                    if sq and sq not in alt_seqs:
                                        alt_seqs.append(sq)
                        if alt_seqs:
                            el_copy_groups.append(alt_seqs)
                            for sq in alt_seqs:
                                el_copy_ids.update(sq)
                    el_copy_bias_val = 3.3 if len(el_copy_groups) == 1 else 2.5
                else:
                    base_words = desk_words if el_spaced else [desk_el_str]
                    if not base_words:
                        base_words = el_ctoks
                    for bw in dict.fromkeys(w for w in base_words if w):
                        alt_seqs = []
                        bw_sp = _has_latin_or_spaced_words(bw) or el_spaced
                        for rv in ([bw, " " + bw] if bw_sp else [bw]):
                            sq = _valid_copy_seq(rv)
                            if sq and sq not in alt_seqs:
                                alt_seqs.append(sq)
                        for ct in el_ctoks:
                            if ct != bw and self.core.ltm._token_match_pair(bw, ct):
                                for rv in ([ct, " " + ct] if _has_latin_or_spaced_words(ct) or el_spaced else [ct]):
                                    sq = _valid_copy_seq(rv)
                                    if sq and sq not in alt_seqs:
                                        alt_seqs.append(sq)
                        if alt_seqs:
                            el_copy_groups.append(alt_seqs)
                            for sq in alt_seqs:
                                el_copy_ids.update(sq)

        for c_idx in range(max(1, n_candidates)):
            if desk_focus_prompt_ids is not None and c_idx == 1 and max(1, n_candidates) >= 2:
                _generate_and_score(
                    0.0,
                    1.18,
                    prompt_override=desk_focus_prompt_ids,
                    slot_copy_ids=el_copy_ids or None,
                    slot_copy_groups=el_copy_groups or None,
                    slot_copy_bias=el_copy_bias_val if el_copy_groups else 0.0,
                )
            elif c_idx == 1 and max(1, n_candidates) >= 2 and el_copy_groups and not (use_in_ctx_cand and max(1, n_candidates) == 2):
                if has_chat_evidence:
                    _generate_and_score(
                        0.0,
                        1.18,
                        prompt_override=None,
                        slot_copy_ids=el_copy_ids,
                        slot_copy_groups=el_copy_groups,
                        slot_copy_bias=el_copy_bias_val,
                    )
                    if q_focus_ctx_ids is not None:
                        _generate_and_score(
                            0.0,
                            1.18,
                            prompt_override=q_focus_ctx_ids,
                            slot_copy_ids=el_copy_ids,
                            slot_copy_groups=el_copy_groups,
                            slot_copy_bias=el_copy_bias_val,
                        )
                else:
                    _generate_and_score(
                        0.0,
                        1.18,
                        prompt_override=q_focus_ctx_ids,
                        slot_copy_ids=el_copy_ids,
                        slot_copy_groups=el_copy_groups,
                        slot_copy_bias=el_copy_bias_val,
                    )
            elif use_in_ctx_cand and (
                (max(1, n_candidates) == 2 and c_idx == 1)
                or (max(1, n_candidates) >= 3 and c_idx == 2)
            ):
                _generate_and_score(
                    0.0,
                    1.18,
                    prompt_override=None,
                    prefix_override=None,
                    use_none_prefix=True,
                )
                if max(1, n_candidates) == 2 and el_copy_groups:
                    _generate_and_score(
                        0.0,
                        1.18,
                        prompt_override=None if has_chat_evidence else q_focus_ctx_ids,
                        slot_copy_ids=el_copy_ids,
                        slot_copy_groups=el_copy_groups,
                        slot_copy_bias=el_copy_bias_val,
                    )
                    if has_chat_evidence and q_focus_ctx_ids is not None:
                        _generate_and_score(
                            0.0,
                            1.18,
                            prompt_override=q_focus_ctx_ids,
                            slot_copy_ids=el_copy_ids,
                            slot_copy_groups=el_copy_groups,
                            slot_copy_bias=el_copy_bias_val,
                        )
                    if (
                        has_chat_evidence
                        and q_focus_single_ids
                        and prefix_tb.speech_act == ACT_ASK_WH
                        and prefix_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED)
                    ):
                        _generate_and_score(
                            0.0,
                            1.18,
                            prompt_override=q_focus_single_ids,
                            slot_copy_ids=el_copy_ids,
                            slot_copy_groups=el_copy_groups,
                            slot_copy_bias=el_copy_bias_val,
                        )
            elif q_focus_ctx_ids is not None and c_idx in (1, 3) and max(1, n_candidates) >= 3:
                foc_temp = 0.0 if c_idx == 1 else temps[c_idx % len(temps)]
                _generate_and_score(foc_temp, 1.18, prompt_override=q_focus_ctx_ids)
            else:
                _generate_and_score(temps[c_idx % len(temps)], 1.18)

        if (
            is_desk_mode
            and desk_active_flag
            and prefix_tb.epistemic_state == STATE_CONTRADICTORY
            and prefix_tb.polarity < 0
            and n_candidates >= 2
        ):
            _generate_and_score(
                0.0,
                1.18,
                prefix_override=self._thought_prefix_from_tbs(
                    [replace(prefix_tb, polarity=1)], surface_hint=surface_hint
                ),
            )
            _generate_and_score(
                0.35,
                1.18,
                prefix_override=self._thought_prefix_from_tbs([], surface_hint=""),
                disable_copy=True,
            )

        if (
            (not desk_active_flag)
            and (not history_dropout)
            and (not is_clean_unk_yn)
            and (not is_novel_unk_entity_q)
            and n_candidates >= 3
        ):
            _generate_and_score(0.0, 1.18, use_none_prefix=True)

        if (
            n_candidates >= 2
            and not history_dropout
            and not desk_active_flag
            and tb.epistemic_state == STATE_UNKNOWN
            and tb.speech_act in (ACT_ASK_YN, ACT_ASK_WH)
            and len(self.history_turns) >= 2
            and q_focus_single_ids
        ):
            _func_u = {
                u.lower()
                for u in (
                    self.lang_stats.connectors
                    + self.lang_stats.leading_determiners
                    + self.lang_stats.copula_endings
                    + self.lang_stats.wh_units
                )
                if u
            }

            def _lex_tokens_for_hist(s_in: str) -> set[str]:
                if _has_latin_or_spaced_words(s_in):
                    ws = {_strip_punct(w).lower() for w in s_in.split()}
                    return {w for w in ws if w and len(w) >= 2 and w not in _func_u}
                return set(self.extractor._content_tokens_for_registry(s_in))

            q_single_ctoks = _lex_tokens_for_hist(q_single_clause)
            prior_hist_ctoks: set[str] = set()
            for _, h_txt in self.history_turns[:-1]:
                prior_hist_ctoks.update(_lex_tokens_for_hist(h_txt))
            if (
                len(q_single_ctoks) >= 2
                and not any(self.core.ltm._token_match_pair(qt, ht) for qt in q_single_ctoks for ht in prior_hist_ctoks)
            ):
                _generate_and_score(0.0, 1.18, prompt_override=q_focus_single_ids)

        if n_candidates >= 3 and len(seen_cand_txts) < 3:
            for extra_t, extra_rp in ((0.48, 1.18), (0.58, 1.20)):
                if len(seen_cand_txts) >= 3:
                    break
                _generate_and_score(extra_t, extra_rp)

        def _is_near_dup(t: str) -> bool:
            ck_t = _canon_key(t)
            for p in recent_assistant_texts:
                ck_p = _canon_key(p)
                if ck_t == ck_p:
                    return True
                if min(len(ck_t), len(ck_p)) >= 4 and (ck_t in ck_p or ck_p in ck_t):
                    return True
                if self._unit_overlap(t, p, None) >= 0.55 or self._unit_overlap(t, p, self.vocab) >= 0.55:
                    return True
            return False

        if (
            n_candidates > 1
            and cands
            and tb.speech_act == ACT_ASK_WH
            and tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED)
            and all(
                (not any(iq for _, iq in self.extractor._split_clauses_with_punct(t)))
                and self.extractor._detect_wh(t) is not None
                for _, t in cands
            )
        ):
            _generate_and_score(0.48, 1.22, prompt_override=q_focus_ctx_ids)
            _generate_and_score(0.62, 1.25, use_none_prefix=has_chat_evidence)

        if n_candidates > 1 and cands and recent_assistant_texts and all(_is_near_dup(txt) for _, txt in cands):
            _generate_and_score(0.68, 1.28)
            if all(_is_near_dup(txt) for _, txt in cands):
                _generate_and_score(0.82, 1.35)

        if (
            n_candidates >= 2
            and use_mmi
            and has_q_turn
            and cands
            and (best_cmi_q < -0.10 or max(s for s, _ in cands) < -2.45)
        ):
            _generate_and_score(0.42, 1.18, prompt_override=q_focus_ctx_ids)

        if cands:
            cands.sort(key=lambda x: -x[0])
            reply = cands[0][1]
        else:
            reply = ""
        self.last_copy_gate_mean = last_cand_gate

        if reply:
            self.history_turns.append((1, reply))
        self._record_assistant_inquiry_state(tb, reply)
        if not self.core.desk.pending_conflict:
            self.core.consolidate_memory(min_confirmations=2)
        return reply, tb

    def read_document(
        self,
        text: str,
        doc_id: str = "doc",
        *,
        memory_layer: str = LAYER_KNOWLEDGE,
        speaker_id: int = 2,
    ) -> dict:
        """Silent reading ingestion feeding `LongTermMemory` (`knowledge` or `personality`) without corrupting `WorkingDesk`."""
        use_neural = self.neural_extractor is not None and self.extractor_mode in ("neural", "hybrid")
        props: list[Proposition] = []
        causal_added = 0
        if use_neural:
            assert self.neural_extractor is not None
            n_props, causal_links, n_raw = self.neural_extractor.extract_propositions_and_causal(
                text,
                self.extractor,
                self.vocab,
                self.lm,
                self.device,
                speaker_id=speaker_id,
                turn_id=0,
                doc_id=doc_id,
            )
            for src_s, src_pol, dst_s, dst_pol in causal_links:
                src_eid = self._resolve_causal_element_id(src_s)
                dst_eid = self._resolve_causal_element_id(dst_s)
                if src_eid != dst_eid:
                    self.core.add_causal_link(src_eid, src_pol, dst_eid, dst_pol)
                    causal_added += 1
            if self.extractor_mode == "neural":
                props = n_props
            else:
                all_stat = self.extractor.extract_propositions(
                    text,
                    speaker_id=speaker_id,
                    turn_id=0,
                    doc_id=doc_id,
                    core=self.core,
                )
                stat_by_s: dict[int, list[Proposition]] = defaultdict(list)
                n_by_s: dict[int, list[Proposition]] = defaultdict(list)
                for sp in all_stat:
                    stat_by_s[sp.sent_idx].append(sp)
                for np in n_props:
                    n_by_s[np.sent_idx].append(np)
                all_s_idxs = sorted(set(stat_by_s.keys()) | set(n_by_s.keys()))
                for s_idx in all_s_idxs:
                    s_stat = stat_by_s.get(s_idx, [])
                    n_sent = n_by_s.get(s_idx, [])
                    if not s_stat:
                        props.extend(n_sent)
                        continue
                    merged_s = list(s_stat)
                    for np in n_sent:
                        if np.entity_id is None:
                            continue
                        matched_sp = False
                        for i_sp, sp in enumerate(merged_s):
                            if (
                                sp.entity_id == np.entity_id
                                and sp.element_id == np.element_id
                                and sp.element_id != REL_IS_A
                            ):
                                if sp.polarity > 0 and np.polarity < 0:
                                    merged_s[i_sp] = replace(sp, polarity=np.polarity)
                                matched_sp = True
                                break
                        if not matched_sp and np.element_id == REL_IS_A and np.target_entity_id is not None:
                            has_same_isa = any(
                                sp.entity_id == np.entity_id
                                and sp.element_id == REL_IS_A
                                and sp.target_entity_id == np.target_entity_id
                                for sp in merged_s
                            )
                            if not has_same_isa:
                                merged_s.append(np)
                    props.extend(merged_s)
        else:
            props.extend(self.extractor.extract_propositions(
                text,
                speaker_id=speaker_id,
                turn_id=0,
                doc_id=doc_id,
                core=self.core,
            ))
        if self.reading_extractor is not None:
            # memory entrance: the learned reading extractor writes the facts (causal links above are kept)
            props = self._reading_props(text, doc_id=doc_id, speaker_id=speaker_id)
        for p in props:
            p.memory_layer = memory_layer
        _attach_sentence_context(props, text)
        rep = self.core.read_document(props, doc_id=doc_id, memory_layer=memory_layer)
        rep["causal_edges_added"] = causal_added
        return rep

    def load_personality(self, text: str, doc_id: str = "personality") -> dict:
        """Seed or extend the assistant's persistent `personality` LTM layer without polluting `WorkingDesk`."""
        return self.read_document(text, doc_id=doc_id, memory_layer=LAYER_PERSONALITY, speaker_id=1)

    def reset_conversation(
        self,
        *,
        clear_memory: bool = False,
        preserve_layers: tuple[str, ...] | None = None,
    ) -> None:
        self.history_turns.clear()
        self.turn_seq = 0
        self._last_turn_emitted_entity_id = None
        self._last_assistant_inquiry_text = ""
        if not clear_memory:
            self.core.reset_conversation()
            self.core.knowledge.metacog = getattr(self, "metacog", None)
            if getattr(getattr(self, "metacog", None), "eval_frozen", False):
                self.metacog.restore_frozen_snapshot()
            return
        keep = (
            (LAYER_PERSONALITY,)
            if (preserve_layers is None and self.core.ltm.claims_by_layer(LAYER_PERSONALITY))
            else tuple(preserve_layers or ())
        )
        if keep:
            self.core.clear_memory_layers(exclude_layers=keep)
            self.core.knowledge.metacog = getattr(self, "metacog", None)
            if getattr(getattr(self, "metacog", None), "eval_frozen", False):
                self.metacog.restore_frozen_snapshot()
            self.extractor.registry = self.core.registry
            return
        prev_trans = self.core._transition
        prev_morph = self.core.morph_suffixes
        prev_matcher = self.core.knowledge.atomic_matcher
        self.core = ProtoMindCore(
            transition_cfg=self.core._transition_cfg,
            init_transition=False,
            enable_innate_inheritance=self.core.knowledge.enable_innate_inheritance,
        )
        self.core._transition = prev_trans
        self.core.morph_suffixes = prev_morph
        self.core.knowledge.atomic_matcher = prev_matcher
        self.core.knowledge.metacog = getattr(self, "metacog", None)
        if getattr(getattr(self, "metacog", None), "eval_frozen", False):
            self.metacog.restore_frozen_snapshot()
        self.extractor.registry = self.core.registry

    def save(self, out_dir: str | Path) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        if isinstance(self.vocab, MinimalSubstitutionTokenizer):
            self.vocab.save(d / "dynamic_unit_tokenizer.json")
            tok_kind = "dynamic_unit"
        elif isinstance(self.vocab, UnitTokenizer):
            self.vocab.save(d / "unit_tokenizer.json")
            tok_kind = "unit"
        else:
            (d / "vocab.json").write_text(json.dumps(self.vocab.itos, ensure_ascii=False), encoding="utf-8")
            tok_kind = "char"
        (d / "model_config.json").write_text(
            json.dumps({**self.lm.config(), "model_type": "protomind", "tokenizer": tok_kind}, indent=1),
            encoding="utf-8",
        )
        torch.save(self.lm.state_dict(), d / "model.pt")
        torch.save(self.embedder.state_dict(), d / "embedder.pt")
        torch.save(self.projector.state_dict(), d / "projector.pt")
        torch.save(self.metacog.state_dict(), d / "metacog.pt")
        if self.neural_extractor is not None:
            torch.save(self.neural_extractor.state_dict(), d / "neural_extractor.pt")
            (d / "neural_extractor_config.json").write_text(
                json.dumps(self.neural_extractor.config(), indent=1), encoding="utf-8"
            )
        if self.concept_jepa is not None:
            torch.save(self.concept_jepa.state_dict(), d / "concept_jepa.pt")
            (d / "concept_jepa_config.json").write_text(
                json.dumps(self.concept_jepa.config(), indent=1), encoding="utf-8"
            )
        matcher = self.core.knowledge.atomic_matcher
        if matcher is not None and hasattr(matcher, "adapter"):
            from models.atomic_matcher import save_cross_encoder

            save_cross_encoder(d / "atomic_matcher.pt", matcher.adapter, matcher.heads,
                               extra={"min_confidence": getattr(matcher, "min_confidence", 0.0)})
        elif matcher is not None and hasattr(matcher, "head"):
            from models.atomic_matcher import save_atomic_matcher

            save_atomic_matcher(d / "atomic_matcher.pt", matcher.head, extra={"min_confidence": getattr(matcher, "min_confidence", 0.0)})
        if getattr(self, "reading_extractor", None) is not None:
            from models.reading_extractor import save_reading_extractor

            save_reading_extractor(
                d / "reading_extractor.pt",
                self.reading_extractor.adapter,
                extra={"version": int(getattr(self.reading_extractor, "version", 3))},
            )
        if getattr(self, "speech_realizer", None) is not None:
            from models.speech_realizer import save_speech_realizer

            save_speech_realizer(
                d / "speech_realizer.pt",
                self.speech_realizer.adapter,
                extra={
                    "max_new": int(getattr(self.speech_realizer, "max_new", 40)),
                    "version": int(getattr(self.speech_realizer, "version", 1)),
                },
            )
        if getattr(self, "epistemic_calibrator", None) is not None:
            self.epistemic_calibrator.save(d / "epistemic_calibrator.json")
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
        if (d / "dynamic_unit_tokenizer.json").exists():
            vocab: AnySubwordTokenizer | CharVocab = MinimalSubstitutionTokenizer.load(
                d / "dynamic_unit_tokenizer.json"
            )
        elif (d / "unit_tokenizer.json").exists():
            vocab = UnitTokenizer.load(d / "unit_tokenizer.json")
        else:
            vocab = CharVocab(json.loads((d / "vocab.json").read_text(encoding="utf-8")))
        cfg = json.loads((d / "model_config.json").read_text(encoding="utf-8"))
        lm = ProtoMindLM.from_config(len(vocab), cfg)
        lm.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        lm = lm.to(dev)

        if (d / "embedder.pt").exists():
            embedder = ThoughtBoxEmbedder.from_state_dict(
                torch.load(d / "embedder.pt", map_location=dev, weights_only=True),
                d_model=cfg["d_model"],
                n_prefix=cfg.get("n_prefix", 4),
            ).to(dev)
        else:
            embedder = ThoughtBoxEmbedder(d_model=cfg["d_model"], n_prefix=cfg.get("n_prefix", 4)).to(dev)

        projector = WorkspaceProjector(d_model=cfg["d_model"]).to(dev)
        if (d / "projector.pt").exists():
            projector.load_state_dict(torch.load(d / "projector.pt", map_location=dev, weights_only=True))

        metacog = MetacognitiveController(d_model=cfg["d_model"], calibrated_init=False).to(dev)
        if (d / "metacog.pt").exists():
            sd_meta = torch.load(d / "metacog.pt", map_location=dev, weights_only=True)
            incompat = metacog.load_state_dict(sd_meta, strict=False)
            extra_missing = set(incompat.missing_keys) - MetacognitiveController.OPTIONAL_NEW_STATE_KEYS - MetacognitiveController.LEGACY_OPTIONAL_STATE_KEYS
            if extra_missing or incompat.unexpected_keys:
                raise RuntimeError(
                    f"metacog.pt schema mismatch: missing={sorted(extra_missing)}, unexpected={sorted(incompat.unexpected_keys)}"
                )

        neural_ext: NeuralWorkspaceExtractor | None = None
        if (d / "neural_extractor.pt").exists():
            ne_cfg = (
                json.loads((d / "neural_extractor_config.json").read_text(encoding="utf-8"))
                if (d / "neural_extractor_config.json").exists()
                else {"d_model": cfg["d_model"]}
            )
            neural_ext = NeuralWorkspaceExtractor(**ne_cfg).to(dev)
            neural_ext.load_state_dict(torch.load(d / "neural_extractor.pt", map_location=dev, weights_only=True))

        concept_jepa: ConceptJEPA | None = None
        if (d / "concept_jepa.pt").exists():
            cj_cfg = (
                json.loads((d / "concept_jepa_config.json").read_text(encoding="utf-8"))
                if (d / "concept_jepa_config.json").exists()
                else {"d_model": cfg["d_model"]}
            )
            concept_jepa = ConceptJEPA(**cj_cfg).to(dev)
            concept_jepa.load_state_dict(torch.load(d / "concept_jepa.pt", map_location=dev, weights_only=True))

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

        agent = cls(
            vocab,
            lm,
            embedder,
            projector,
            core,
            tree,
            lang_stats,
            device=dev,
            metacog=metacog,
            neural_extractor=neural_ext,
            concept_jepa=concept_jepa,
        )
        if (d / "atomic_matcher.pt").exists():
            agent.attach_atomic_matcher(d / "atomic_matcher.pt")
        if (d / "reading_extractor.pt").exists():
            agent.attach_reading_extractor(d / "reading_extractor.pt")
        if (d / "speech_realizer.pt").exists():
            agent.attach_speech_realizer(d / "speech_realizer.pt")
        if (d / "epistemic_calibrator.json").exists():
            agent.attach_epistemic_calibrator(d / "epistemic_calibrator.json")
        if (d / "epistemic_gate_step3a.pt").exists():
            agent.attach_epistemic_gate(d / "epistemic_gate_step3a.pt")
        return agent
