"""Reading extractor: our own ProtoMindLM + a DETACHABLE extraction-only LoRA that writes the facts a sentence states.

Memory entrance (2026-12-05 goal). One sentence (with the previous sentence as context, for pronouns) is turned into
zero or more atomic facts, one per line:

    <subject> | = | <category> | +        IS_A (the subject is a kind of the category)
    <subject> | : | <property> | -        property in plain affirmative form, polarity +1 / -1

The separators are language-independent symbols; subjects, categories and properties are copied / rewritten from the
sentence by the LM itself (no word lists). Because a property is always written in affirmative form and its polarity
is a separate field, a negation inside a predicate ("…せず、…", "never …") becomes polarity -1, a classification
sentence yields only the IS_A line (no double registration as a property), a relative clause / appositive yields both
the IS_A and the property with the bare subject, and a concessive sentence yields one fact per half with its own
subject. Multi-step reasoning (inheritance, exceptions, contradiction) stays in ProtoMind (Principle #4).

The base LM weights never change: the LoRA (`models.atomic_matcher.LoRAAdapter`) is patched in only inside
`adapter.active(lm)` during extraction, so conversation generation is bit-identical with or without it.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.atomic_matcher import LoRAAdapter

SEP = " | "
PREV_SUBJ = "@prev"
_PREV_SUBJ_BYTES = b"@prev"


def resolve_prev_subjects(
    facts: Sequence[dict[str, Any]],
    init_subj: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Resolve emission-order `@prev` subjects across a sequence of facts, returning `(resolved_facts, last_subj)`."""
    cur = init_subj
    out: list[dict[str, Any]] = []
    for raw_f in facts:
        f = dict(raw_f)
        act = str(f.get("act", "A")).strip() or "A"
        subj = str(f.get("subject", "")).strip()
        if act != "C" and subj and subj != "-":
            if subj == PREV_SUBJ:
                if cur:
                    f["subject"] = cur
            else:
                cur = subj
        cs = str(f.get("condition_subject", "")).strip()
        if cs == PREV_SUBJ and cur:
            f["condition_subject"] = cur
        out.append(f)
    return out, cur
REL_SYM = {"is_a": "=", "property": ":", "none": "-"}
SYM_REL = {v: k for k, v in REL_SYM.items()}
POL_SYM = {1: "+", -1: "-", 0: "0"}
SYM_POL = {"+": 1, "-": -1, "0": 0}
ACT_VALID = frozenset({"A", "Q", "W", "C", "R"})
FRAME_TO_SYM = {"direct": "-", "hearsay_or_draft": "~", "correction": "*", "explicit_uncertain": "?u"}
SYM_TO_FRAME = {v: k for k, v in FRAME_TO_SYM.items()}
CKIND_VALID = frozenset({"-", "?", "!"})


def _norm_fact_v4(f: dict[str, Any]) -> dict[str, Any]:
    act = str(f.get("act", "A")).strip() or "A"
    rel = str(f.get("relation", "property")).strip() or "property"
    pol = int(f.get("polarity", 1))
    sf = str(f.get("source_frame", "direct")).strip() or "direct"
    exp_u = bool(f.get("explicit_uncertain", False))
    ce = bool(f.get("condition_exclusive", False))
    cs = str(f.get("condition_subject", "")).strip()
    ct = str(f.get("condition_text", "")).strip()
    ico = bool(f.get("is_condition_obs", act == "C"))
    return {
        "act": act,
        "subject": str(f.get("subject", "")).strip(),
        "relation": rel,
        "object": str(f.get("object", "")).strip(),
        "polarity": pol,
        "source_frame": sf,
        "explicit_uncertain": exp_u,
        "condition_exclusive": ce,
        "condition_subject": cs,
        "condition_text": ct,
        "is_condition_obs": ico,
    }


def linearize(facts: Sequence[dict[str, Any]]) -> str:
    return "\n".join(
        f"{f['subject']}{SEP}{REL_SYM[f['relation']]}{SEP}{f['object']}{SEP}{POL_SYM[int(f['polarity'])]}"
        for f in facts
    )


def linearize_v4(facts: Sequence[dict[str, Any]]) -> str:
    """8-column symbolic representation: `<act> | <subj> | <rel> | <obj> | <pol> | <frame> | <ckind> | <cond>`."""
    lines: list[str] = []
    for raw in facts:
        f = _norm_fact_v4(raw)
        act = f["act"]
        subj = f["subject"] or "-"
        rel_s = REL_SYM.get(f["relation"], "-")
        obj = f["object"] or "-"
        pol_s = POL_SYM.get(int(f["polarity"]), "0")
        if f["explicit_uncertain"]:
            frame_s = "?u"
        elif f["source_frame"] == "hearsay_or_draft":
            frame_s = "~"
        elif f["source_frame"] == "correction":
            frame_s = "*"
        else:
            frame_s = "-"
        if f["condition_text"]:
            ckind_s = "!" if f["condition_exclusive"] else "?"
            cond_s = f"{f['condition_subject']} :: {f['condition_text']}" if f["condition_subject"] else f["condition_text"]
        else:
            ckind_s = "-"
            cond_s = "-"
        lines.append(SEP.join((act, subj, rel_s, obj, pol_s, frame_s, ckind_s, cond_s)))
    return "\n".join(lines)


def parse_lines(text: str) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for line in text.split("\n"):
        raw_line = line.strip()
        if not raw_line:
            continue
        parts = [p.strip() for p in re.split(r"\s*\|\s*", raw_line)]
        if len(parts) == 4:
            if parts[1] not in ("=", ":") or parts[3] not in ("+", "-") or not parts[0] or not parts[2]:
                continue
            if parts[1] == "=" and parts[2] == PREV_SUBJ:
                continue
            f = {"subject": parts[0], "relation": SYM_REL[parts[1]], "object": parts[2], "polarity": SYM_POL[parts[3]]}
            if f not in facts:
                facts.append(f)
        elif len(parts) == 8:
            act, subj_p, rel_p, obj_p, pol_p, frame_p, ckind_p, cond_p = parts
            if (
                act not in ACT_VALID
                or rel_p not in SYM_REL
                or pol_p not in SYM_POL
                or frame_p not in SYM_TO_FRAME
                or ckind_p not in CKIND_VALID
            ):
                continue
            subj = "" if subj_p == "-" else subj_p
            obj = "" if obj_p == "-" else obj_p
            if act in ("A", "Q", "R") and (not subj or not obj or rel_p == "-"):
                continue
            if act in ("A", "Q", "R") and rel_p == "=" and obj == PREV_SUBJ:
                continue
            if act == "C" and (not obj or pol_p not in ("+", "-")):
                continue
            if act != "W" and cond_p == "-" and ckind_p != "-":
                continue
            cond_subj = ""
            cond_text = ""
            if cond_p and cond_p != "-":
                if cond_p.count("::") > 1:
                    continue
                if "::" in cond_p:
                    cs_raw, ct_raw = cond_p.split("::", 1)
                    cond_subj = cs_raw.strip()
                    cond_text = ct_raw.strip()
                else:
                    cond_text = cond_p.strip()
                if not cond_text:
                    continue
            exp_u = (frame_p == "?u")
            sf = "direct" if frame_p in ("-", "?u") else SYM_TO_FRAME[frame_p]
            f = {
                "act": act,
                "subject": subj,
                "relation": SYM_REL[rel_p],
                "object": obj,
                "polarity": SYM_POL[pol_p],
                "source_frame": sf,
                "explicit_uncertain": exp_u,
                "condition_exclusive": (ckind_p == "!"),
                "condition_subject": cond_subj,
                "condition_text": cond_text,
                "is_condition_obs": (act == "C"),
            }
            if f not in facts:
                facts.append(f)
    return facts


def lcs_predicate_anchor(obj: str, sent: str, max_chars: int = 24) -> str:
    """Short verbatim predicate anchor from longest common substring of `obj` and `sent`."""
    o = str(obj or "").strip()
    s = str(sent or "").strip()
    if not o:
        return "-"
    m = difflib.SequenceMatcher(None, o.lower(), s.lower(), autojunk=False).find_longest_match(0, len(o), 0, len(s))
    anc = o[m.a : m.a + m.size].strip() if m.size >= 3 else o
    if len(anc) > max_chars:
        if anc.isascii():
            trimmed = anc[:max_chars].rsplit(" ", 1)[0].strip()
            anc = trimmed or anc[:max_chars]
        else:
            anc = anc[:max_chars]
    return anc.strip() or o[:max_chars].strip() or "-"


def linearize_v5_stage1(facts: Sequence[dict[str, Any]], sentence: str) -> str:
    """7-column Stage-1 representation: `<act> | <subj> | <rel> | <target_or_anchor> | <pol> | <frame> | <ckind>`."""
    lines: list[str] = []
    for raw in facts:
        f = _norm_fact_v4(raw)
        act = f["act"]
        sf = f["source_frame"]
        if act == "R":
            act = "A"
            sf = "correction"
        subj = f["subject"] or "-"
        rel_s = REL_SYM.get(f["relation"], "-")
        obj = f["object"]
        if rel_s == "=":
            tgt = obj or "-"
        elif act == "W":
            tgt = "-"
        else:
            tgt = lcs_predicate_anchor(obj, sentence)
        pol_s = POL_SYM.get(int(f["polarity"]), "0")
        if f["explicit_uncertain"]:
            frame_s = "?u"
        elif sf == "hearsay_or_draft":
            frame_s = "~"
        elif sf == "correction":
            frame_s = "*"
        else:
            frame_s = "-"
        ckind_s = "!" if f["condition_exclusive"] else ("?" if f["condition_text"] else "-")
        lines.append(SEP.join((act, subj, rel_s, tgt, pol_s, frame_s, ckind_s)))
    return "\n".join(lines)


def parse_lines_v5_stage1(text: str) -> list[dict[str, Any]]:
    """Parse 7-column Stage-1 symbolic lines."""
    facts: list[dict[str, Any]] = []
    s1_acts = frozenset({"A", "Q", "W", "C"})
    for line in text.split("\n"):
        raw_line = line.strip()
        if not raw_line:
            continue
        parts = [p.strip() for p in re.split(r"\s*\|\s*", raw_line)]
        if len(parts) != 7:
            continue
        act, subj_p, rel_p, tgt_p, pol_p, frame_p, ckind_p = parts
        if (
            act not in s1_acts
            or rel_p not in SYM_REL
            or pol_p not in SYM_POL
            or frame_p not in SYM_TO_FRAME
            or ckind_p not in CKIND_VALID
        ):
            continue
        subj = "" if subj_p == "-" else subj_p
        tgt = "" if tgt_p == "-" else tgt_p
        if act in ("A", "Q") and (not subj or rel_p == "-" or not tgt):
            continue
        if act == "C" and (not tgt or pol_p not in ("+", "-")):
            continue
        exp_u = (frame_p == "?u")
        sf = "direct" if frame_p in ("-", "?u") else SYM_TO_FRAME[frame_p]
        f = {
            "act": act,
            "subject": subj,
            "relation": SYM_REL[rel_p],
            "object": tgt,
            "polarity": SYM_POL[pol_p],
            "source_frame": sf,
            "explicit_uncertain": exp_u,
            "condition_exclusive": (ckind_p == "!"),
            "condition_subject": "",
            "condition_text": "",
            "is_condition_obs": (act == "C"),
            "has_condition": (ckind_p != "-"),
            "anchor": ("" if rel_p == "=" else tgt),
        }
        if f not in facts:
            facts.append(f)
    return facts


class ReadingInput:
    """`[TURN_A] previous sentence ... current sentence [TURN_B]` -> facts `[DOC_SEP]`."""

    def __init__(
        self,
        vocab: Any,
        max_prev: int = 64,
        max_sent: int = 96,
        max_out: int = 128,
        max_roster: int = 0,
    ) -> None:
        self.vocab = vocab
        from models.char_lm import DOC_SEP, TURN_A, TURN_B

        sp = getattr(vocab, "special_to_id", None)
        if sp:
            self.turn_a, self.turn_b, self.end = sp[TURN_A], sp[TURN_B], sp[DOC_SEP]
        else:  # character vocab (tests)
            self.turn_a, self.turn_b, self.end = (vocab.encode(t)[0] for t in (TURN_A, TURN_B, DOC_SEP))
        nl = vocab.encode("\n")
        self.nl = nl[-1:] if nl else []
        self.max_prev, self.max_sent, self.max_out = int(max_prev), int(max_sent), int(max_out)
        self.max_roster = int(max_roster)

    def prompt(self, sentence: str, prev: str = "", roster: Sequence[str] | None = None) -> list[int]:
        p = self.vocab.encode(prev.strip())[-self.max_prev:] if prev.strip() else []
        s = self.vocab.encode(sentence.strip())[: self.max_sent]
        if self.max_roster > 0:
            clean_r: list[str] = []
            seen_r: set[str] = set()
            if roster:
                for item in roster:
                    s_item = str(item or "").strip()
                    if s_item and s_item != "-" and s_item.casefold() not in seen_r:
                        seen_r.add(s_item.casefold())
                        clean_r.append(s_item)
            if not clean_r:
                r = self.vocab.encode("@ -")[: self.max_roster]
            else:
                prefix_ids = self.vocab.encode("@ ")
                sep_ids = self.vocab.encode(" ; ")
                r = list(prefix_ids[: self.max_roster])
                added = False
                for item in clean_r:
                    item_ids = self.vocab.encode(item)
                    cand_add = (sep_ids + item_ids) if added else item_ids
                    if len(r) + len(cand_add) <= self.max_roster:
                        r.extend(cand_add)
                        added = True
                    elif not added:
                        rem = max(0, self.max_roster - len(r))
                        r.extend(item_ids[:rem])
                        break
                    else:
                        break
            return [self.turn_a] + r + self.nl + (p + self.nl if p else []) + s + [self.turn_b]
        return [self.turn_a] + p + (self.nl if p else []) + s + [self.turn_b]

    def target(self, facts: Sequence[dict[str, Any]], *, version: int = 3, sentence: str = "") -> list[int]:
        if facts:
            if version == 5:
                body_str = linearize_v5_stage1(facts, sentence)
            elif version >= 4:
                body_str = linearize_v4(facts)
            else:
                body_str = linearize(facts)
            body = self.vocab.encode(body_str)
        else:
            body = []
        return body[: self.max_out - 1] + [self.end]


def _fold_ascii_bytes(b: bytes) -> bytes:
    return bytes(c + 32 if 65 <= c <= 90 else c for c in b)


def _norm_ws_bytes(b: bytes) -> bytes:
    return re.sub(rb"[ \t]+", b" ", b)


def _build_span_sources(
    sentence: str, prev: str, roster: Sequence[str] | None
) -> tuple[tuple[str, ...], tuple[bytes, ...]]:
    raw_srcs = [sentence.strip(), prev.strip()]
    if roster:
        raw_srcs.extend(str(r).strip() for r in roster if r and str(r).strip())
    srcs_low = tuple(" ".join(s.split()).lower() for s in raw_srcs if s)
    srcs_bytes_low = tuple(s.encode("utf-8") for s in srcs_low)
    return srcs_low, srcs_bytes_low


def _norm_sig_field(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip().lower())


def _has_self_contradiction(facts: Sequence[dict[str, Any]]) -> bool:
    """True when decoded facts assert both polarity +1 and -1 with identical signature."""
    by_sig: dict[tuple[Any, ...], set[int]] = {}
    for f in facts:
        pol = int(f.get("polarity", 0))
        if pol not in (-1, 1):
            continue
        sig = (
            str(f.get("act", "A")),
            _norm_sig_field(f.get("subject", "")),
            str(f.get("relation", "property")),
            _norm_sig_field(f.get("object", "")),
            str(f.get("source_frame", "direct")),
            _norm_sig_field(f.get("condition_subject", "")),
            _norm_sig_field(f.get("condition_text", "")),
            bool(f.get("condition_exclusive", False)),
            bool(f.get("explicit_uncertain", False)),
        )
        pols = by_sig.setdefault(sig, set())
        pols.add(pol)
        if -1 in pols and 1 in pols:
            return True
    return False


def _has_duplicate_facts(facts: Sequence[dict[str, Any]]) -> bool:
    """True when decoded facts repeat identical normalized `(act, subject, relation, object, polarity)` rows."""
    seen: set[tuple[Any, ...]] = set()
    for f in facts:
        sig = (
            str(f.get("act", "A")),
            _norm_sig_field(f.get("subject", "")),
            str(f.get("relation", "property")),
            _norm_sig_field(f.get("object", "")),
            int(f.get("polarity", 0)),
        )
        if sig in seen:
            return True
        seen.add(sig)
    return False


def _longest_common_substring_len(a: str, b: str) -> int:
    """Length of the longest contiguous substring common to `a` and `b`."""
    if not a or not b:
        return 0
    best = 0
    dp = [0] * (len(b) + 1)
    for ca in a:
        nxt = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                val = dp[j - 1] + 1
                nxt[j] = val
                if val > best:
                    best = val
        dp = nxt
    return best


def _beam_candidate_quality_key(
    facts: Sequence[dict[str, Any]],
    sentence: str,
    rank_idx: int,
) -> tuple[int, int]:
    """Language-independent grounded coverage ranker (contiguous LCS threshold, tie-broken by beam rank)."""
    sent_low = _norm_sig_field(sentence)
    grounded: set[tuple[str, str]] = set()
    for f in facts:
        rel = str(f.get("relation", ""))
        obj_low = _norm_sig_field(f.get("object", ""))
        if not obj_low:
            continue
        thr = 0.85 if rel == "is_a" else 0.66
        if obj_low in sent_low or (_longest_common_substring_len(obj_low, sent_low) / float(len(obj_low))) >= thr:
            grounded.add((rel, obj_low))
    return (len(grounded), -int(rank_idx))


class ReadingExtractor:
    """Runtime wrapper: greedy decoding with the extraction LoRA active; results are cached per (constrain, schema, beam, roster, prev, sentence)."""

    def __init__(
        self,
        lm: nn.Module,
        vocab: Any,
        adapter: LoRAAdapter,
        device: torch.device,
        *,
        max_new: int = 120,
        version: int = 3,
        constrain_subject_span: bool = False,
        constrain_v4_schema: bool | None = None,
        use_roster: bool = False,
        resolve_contradiction_beam: bool = False,
    ) -> None:
        self.lm = lm
        self.vocab = vocab
        self.adapter = adapter.to(device).eval()
        self.device = device
        self.version = int(version)
        if self.version == 5:
            self.inp = ReadingInput(vocab, max_prev=80, max_sent=128, max_out=240, max_roster=48)
            self.max_new = max(int(max_new), 240)
            self.use_roster = True
        elif self.version == 4 and use_roster:
            self.inp = ReadingInput(vocab, max_prev=64, max_sent=120, max_out=280, max_roster=44)
            self.max_new = max(int(max_new), 280)
            self.use_roster = True
        elif self.version >= 4:
            self.inp = ReadingInput(vocab, max_prev=80, max_sent=128, max_out=288)
            self.max_new = max(int(max_new), 280)
            self.use_roster = bool(use_roster)
        else:
            self.inp = ReadingInput(vocab)
            self.max_new = int(max_new)
            self.use_roster = bool(use_roster)
        self.constrain_subject_span = bool(constrain_subject_span)
        self.constrain_v4_schema = bool(self.version == 4) if constrain_v4_schema is None else bool(constrain_v4_schema)
        self.resolve_contradiction_beam = bool(resolve_contradiction_beam)
        self.beam_contradiction_triggers = 0
        self.beam_contradiction_resolved = 0
        self._schema_toks = self._build_schema_tokens()
        self._cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

    def _build_schema_tokens(self) -> dict[str, int]:
        toks: dict[str, int] = {}
        for sym in (" ", "|", "\n", "=", ":", "-", "+", "0", "~", "*", "?", "u", "!"):
            try:
                ids = self.vocab.encode(sym)
            except Exception:
                ids = []
            if len(ids) == 1:
                toks[sym] = int(ids[0])
        if "\n" not in toks and self.inp.nl:
            toks["\n"] = int(self.inp.nl[0])
        return toks

    def _closed_cell_ids(self, cell: str, valid_syms: tuple[str, ...], close_ids: list[int]) -> list[int] | None:
        sp_id = self._schema_toks.get(" ")
        cell_s = cell.strip()
        cand_ids: list[int] = []
        if cell == "":
            if sp_id is not None:
                cand_ids.append(sp_id)
            for sym in valid_syms:
                tid = self._schema_toks.get(sym[0])
                if tid is not None and tid not in cand_ids:
                    cand_ids.append(tid)
        elif cell_s == "":
            for sym in valid_syms:
                tid = self._schema_toks.get(sym[0])
                if tid is not None and tid not in cand_ids:
                    cand_ids.append(tid)
        elif cell_s == "?" and "?u" in valid_syms:
            u_id = self._schema_toks.get("u")
            if u_id is not None:
                cand_ids.append(u_id)
        elif cell_s in valid_syms:
            if not cell.endswith(" ") and sp_id is not None:
                cand_ids.append(sp_id)
            for cid in close_ids:
                if cid is not None and cid not in cand_ids:
                    cand_ids.append(cid)
        else:
            return None
        return cand_ids or None

    def _v4_schema_state(self, out: list[int]) -> tuple[list[int] | None, bool, str]:
        if self.version != 4 or not self.constrain_v4_schema:
            return None, False, ""
        cur_line = self.vocab.decode(out).rsplit("\n", 1)[-1]
        parts = cur_line.split("|")
        col = len(parts) - 1
        if col < 2 or col > 7:
            return None, False, ""
        act = parts[0].strip()
        if act not in ACT_VALID:
            return None, False, ""
        pipe_id = self._schema_toks.get("|")
        if pipe_id is None:
            return None, False, ""
        cell = parts[-1]
        if col == 2:
            valid = ("=", ":") if act in ("A", "Q", "R") else ("-",)
            return self._closed_cell_ids(cell, valid, [pipe_id]), False, ""
        if col == 4:
            valid = ("+", "-") if act in ("A", "C", "R") else ("0",)
            return self._closed_cell_ids(cell, valid, [pipe_id]), False, ""
        if col == 5:
            valid = ("-", "~", "*", "?u") if act in ("A", "R") else ("-",)
            return self._closed_cell_ids(cell, valid, [pipe_id]), False, ""
        if col == 6:
            valid = ("-", "?", "!") if act in ("A", "R") else ("-",)
            return self._closed_cell_ids(cell, valid, [pipe_id]), False, ""
        if col == 7:
            if parts[6].strip() == "-":
                nl_id = self.inp.nl[0] if self.inp.nl else self._schema_toks.get("\n")
                close = ([nl_id] if nl_id is not None else []) + [self.inp.end]
                return self._closed_cell_ids(cell, ("-",), close), False, ""
            return None, True, (cell if "::" in cell else "")
        return None, False, ""

    def _v4_schema_allowed_ids(self, out: list[int]) -> tuple[list[int] | None, bool]:
        exact_allowed, forbid_pipe, _ = self._v4_schema_state(out)
        return exact_allowed, forbid_pipe

    def _is_forbidden_free_tok(self, tok_id: int, forbid_pipe: bool, dbl_colon_cell: str) -> bool:
        if tok_id == self.inp.end:
            return False
        if not forbid_pipe and not dbl_colon_cell:
            return False
        tok_s = self.vocab.decode([tok_id])
        if forbid_pipe and "|" in tok_s:
            return True
        if dbl_colon_cell and ("::" in tok_s or (dbl_colon_cell + tok_s).count("::") > 1):
            return True
        return False

    def _span_constrain_col(self, line_txt: str) -> tuple[int | None, str]:
        """Return `(subj_col, act)` when current cell should enforce subject span constraint."""
        subj_col = 1 if self.version >= 4 else 0
        if line_txt.count("|") != subj_col:
            return None, ""
        act = line_txt.split("|", 1)[0].strip() if subj_col == 1 else ""
        return subj_col, act

    def _is_legal_span_token(
        self,
        out: list[int],
        tok: int,
        act: str,
        target_col: int,
        sources_low: tuple[str, ...],
        sources_bytes_low: tuple[bytes, ...],
        has_prev_ctx: bool = False,
    ) -> bool:
        n_special = int(getattr(self.vocab, "n_special", 0))
        sp = getattr(self.vocab, "special_to_id", None)
        if tok == self.inp.end or (n_special > 0 and tok < n_special) or (sp and tok in sp.values()):
            return False
        allow_dash = act in ("C", "W")
        token_bytes = getattr(self.vocab, "token_bytes", None)
        if token_bytes is not None:
            pref_b = b"".join(token_bytes[i] for i in out if n_special <= i < len(token_bytes))
            allow_prev = bool(has_prev_ctx or (b"\n" in pref_b))
            cur_line_b = pref_b.rsplit(b"\n", 1)[-1]
            tok_b = token_bytes[tok] if n_special <= tok < len(token_bytes) else b""
            raw_b = cur_line_b + tok_b
            if target_col > 0:
                if raw_b.count(b"|") < target_col:
                    return False
                raw_b = raw_b.split(b"|", target_col)[target_col]
            cand_b = _norm_ws_bytes(raw_b.lstrip(b" \t"))
            if b"\n" in cand_b or b"\r" in cand_b:
                return False
            if b"|" in cand_b:
                subj_b = cand_b.split(b"|", 1)[0].rstrip(b" \t")
                if not subj_b:
                    return False
                subj_low = _fold_ascii_bytes(subj_b)
                if allow_dash and subj_low == b"-":
                    return True
                if allow_prev and subj_low == _PREV_SUBJ_BYTES:
                    return True
                return any(subj_low in sb for sb in sources_bytes_low)
            if not cand_b:
                return True
            if allow_dash and cand_b == b"-":
                return True
            cand_low = _fold_ascii_bytes(cand_b)
            if allow_prev and _PREV_SUBJ_BYTES.startswith(cand_low):
                return True
            if any(cand_low in sb for sb in sources_bytes_low):
                return True
            # Allow one trailing space as separator right before closing `|`
            trimmed = cand_b.rstrip(b" \t")
            if trimmed and len(cand_b) - len(trimmed) <= 1:
                t_low = _fold_ascii_bytes(trimmed)
                if (
                    (allow_dash and t_low == b"-")
                    or (allow_prev and t_low == _PREV_SUBJ_BYTES)
                    or any(t_low in sb for sb in sources_bytes_low)
                ):
                    return True
            return False

        full_s = self.vocab.decode(out)
        allow_prev_s = bool(has_prev_ctx or ("\n" in full_s))
        cur_line_s = full_s.rsplit("\n", 1)[-1]
        cand_str = cur_line_s + self.vocab.decode([tok])
        if target_col > 0:
            if cand_str.count("|") < target_col:
                return False
            cand_str = cand_str.split("|", target_col)[target_col]
        cand_s = re.sub(r"[ \t]+", " ", cand_str.lstrip(" \t"))
        if "\n" in cand_s or "\r" in cand_s:
            return False
        if "|" in cand_s:
            subj_s = cand_s.split("|", 1)[0].rstrip(" \t")
            if not subj_s:
                return False
            subj_low_s = subj_s.lower()
            if allow_dash and subj_low_s == "-":
                return True
            if allow_prev_s and subj_low_s == PREV_SUBJ:
                return True
            return any(subj_low_s in sl for sl in sources_low)
        if not cand_s:
            return True
        if allow_dash and cand_s == "-":
            return True
        cand_low_s = cand_s.lower()
        if allow_prev_s and PREV_SUBJ.startswith(cand_low_s):
            return True
        if any(cand_low_s in sl for sl in sources_low):
            return True
        trimmed_s = cand_s.rstrip(" \t")
        if trimmed_s and len(cand_s) - len(trimmed_s) <= 1:
            t_low_s = trimmed_s.lower()
            if (
                (allow_dash and t_low_s == "-")
                or (allow_prev_s and t_low_s == PREV_SUBJ)
                or any(t_low_s in sl for sl in sources_low)
            ):
                return True
        return False

    def _is_legal_col1_token(
        self,
        out: list[int],
        tok: int,
        act: str,
        subj_col: int,
        sources_low: tuple[str, ...],
        sources_bytes_low: tuple[bytes, ...],
        has_prev_ctx: bool = False,
    ) -> bool:
        return self._is_legal_span_token(
            out,
            tok,
            act,
            subj_col,
            sources_low,
            sources_bytes_low,
            has_prev_ctx=has_prev_ctx,
        )

    def _pick_next_token(
        self,
        step_logits: torch.Tensor,
        out: list[int],
        sources_low: tuple[str, ...],
        sources_bytes_low: tuple[bytes, ...],
        has_prev_ctx: bool = False,
    ) -> int:
        exact_allowed, forbid_pipe, dbl_colon_cell = self._v4_schema_state(out)
        if exact_allowed:
            return exact_allowed[int(step_logits[exact_allowed].argmax().item())]
        top1 = int(step_logits.argmax().item())
        if forbid_pipe or dbl_colon_cell:
            if not self._is_forbidden_free_tok(top1, forbid_pipe, dbl_colon_cell):
                return top1
            k = min(32, int(step_logits.shape[-1]))
            for tok in torch.topk(step_logits, k=k).indices.tolist():
                itok = int(tok)
                if not self._is_forbidden_free_tok(itok, forbid_pipe, dbl_colon_cell):
                    return itok
            return top1
        if not self.constrain_subject_span or not sources_low or top1 == self.inp.end:
            return top1
        line_txt = self.vocab.decode(out).rsplit("\n", 1)[-1]
        target_col, act = self._span_constrain_col(line_txt)
        if target_col is None:
            return top1
        k = min(32, int(step_logits.shape[-1]))
        cands = torch.topk(step_logits, k=k).indices.tolist()
        for tok in cands:
            if self._is_legal_span_token(
                out,
                int(tok),
                act,
                target_col,
                sources_low,
                sources_bytes_low,
                has_prev_ctx=has_prev_ctx,
            ):
                return int(tok)
        return top1

    @torch.no_grad()
    def _decode_raw(self, sentence: str, prev: str = "", *, roster: Sequence[str] | None = None) -> list[int]:
        ids = self.inp.prompt(sentence, prev, roster=roster) if self.inp.max_roster > 0 else self.inp.prompt(sentence, prev)
        out: list[int] = []
        has_prev_ctx = bool(prev.strip())
        srcs_low, srcs_bytes_low = (
            _build_span_sources(sentence, prev, roster)
            if self.constrain_subject_span
            else ((), ())
        )
        ctx = int(getattr(self.lm, "ctx", 512))
        use_kv = getattr(self.lm, "arch", "") == "modern" and hasattr(self.lm, "forward_with_cache")
        with self.adapter.active(self.lm):
            if use_kv:
                logits, kvs, pos = self.lm.forward_with_cache(torch.tensor([ids[-ctx:]], dtype=torch.long, device=self.device))
                for _ in range(self.max_new):
                    step_logits = logits.reshape(-1, logits.shape[-1])[-1].float()
                    nxt = self._pick_next_token(step_logits, out, srcs_low, srcs_bytes_low, has_prev_ctx=has_prev_ctx)
                    if nxt == self.inp.end or pos >= ctx:
                        break
                    out.append(nxt)
                    logits, kvs, pos = self.lm.forward_with_cache(torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                                                                  past_kvs=kvs, pos_offset=pos)
            else:
                for _ in range(self.max_new):
                    x = torch.tensor([(ids + out)[-ctx:]], dtype=torch.long, device=self.device)
                    step_logits = self.lm(x)[0, -1].float()
                    nxt = self._pick_next_token(step_logits, out, srcs_low, srcs_bytes_low, has_prev_ctx=has_prev_ctx)
                    if nxt == self.inp.end:
                        break
                    out.append(nxt)
        return out

    def _top_next_candidates(
        self,
        step_logits: torch.Tensor,
        out: list[int],
        beam_size: int,
        sources_low: tuple[str, ...],
        sources_bytes_low: tuple[bytes, ...],
        has_prev_ctx: bool = False,
    ) -> list[tuple[int, float]]:
        logp = torch.log_softmax(step_logits, dim=-1)
        exact_allowed, forbid_pipe, dbl_colon_cell = self._v4_schema_state(out)
        if exact_allowed:
            scored = [(t, float(logp[t].item())) for t in exact_allowed]
            scored.sort(key=lambda item: item[1], reverse=True)
            return scored[:beam_size]
        target_col: int | None = None
        act = ""
        if self.constrain_subject_span and sources_low:
            line_txt = self.vocab.decode(out).rsplit("\n", 1)[-1]
            target_col, act = self._span_constrain_col(line_txt)
        need_constrain = target_col is not None
        k = min(32 if (need_constrain or forbid_pipe or dbl_colon_cell) else beam_size, int(step_logits.shape[-1]))
        top_vals, top_ids = torch.topk(logp, k=k)
        cands: list[tuple[int, float]] = []
        for val, tok in zip(top_vals.tolist(), top_ids.tolist()):
            itok = int(tok)
            if self._is_forbidden_free_tok(itok, forbid_pipe, dbl_colon_cell):
                continue
            if need_constrain and itok != self.inp.end:
                assert target_col is not None
                if not self._is_legal_span_token(
                    out,
                    itok,
                    act,
                    target_col,
                    sources_low,
                    sources_bytes_low,
                    has_prev_ctx=has_prev_ctx,
                ):
                    continue
            cands.append((itok, float(val)))
            if len(cands) >= beam_size:
                break
        if not cands and top_ids.numel() > 0:
            cands.append((int(top_ids[0].item()), float(top_vals[0].item())))
        return cands

    @torch.no_grad()
    def _decode_beam_candidates(
        self,
        sentence: str,
        prev: str = "",
        *,
        roster: Sequence[str] | None = None,
        beam_size: int = 4,
    ) -> list[list[int]]:
        """Deterministic beam search returning sequences sorted by length-normalized log-prob."""
        beam_size = max(1, int(beam_size))
        ids = self.inp.prompt(sentence, prev, roster=roster) if self.inp.max_roster > 0 else self.inp.prompt(sentence, prev)
        has_prev_ctx = bool(prev.strip())
        srcs_low, srcs_bytes_low = (
            _build_span_sources(sentence, prev, roster)
            if self.constrain_subject_span
            else ((), ())
        )
        ctx = int(getattr(self.lm, "ctx", 512))
        use_kv = getattr(self.lm, "arch", "") == "modern" and hasattr(self.lm, "forward_with_cache")
        prompt_ids = ids[-ctx:]
        finished: list[tuple[float, list[int]]] = []
        active: list[tuple[float, list[int], Any, int]] = []
        with self.adapter.active(self.lm):
            if use_kv:
                logits, kvs0, pos0 = self.lm.forward_with_cache(torch.tensor([prompt_ids], dtype=torch.long, device=self.device))
            else:
                logits = self.lm(torch.tensor([prompt_ids], dtype=torch.long, device=self.device))
                kvs0, pos0 = None, len(prompt_ids)
            step_logits = logits.reshape(-1, logits.shape[-1])[-1].float()
            for tok, lp in self._top_next_candidates(step_logits, [], beam_size, srcs_low, srcs_bytes_low, has_prev_ctx=has_prev_ctx):
                if tok == self.inp.end or pos0 >= ctx:
                    finished.append((lp, [] if tok == self.inp.end else [tok]))
                else:
                    active.append((lp, [tok], kvs0, pos0))

            for _ in range(max(0, self.max_new - 1)):
                if not active:
                    break
                proposals: list[tuple[float, float, bool, list[int], Any, int]] = []
                for cum_lp, toks, kvs, pos in active:
                    if use_kv:
                        step_logits_t, new_kvs, new_pos = self.lm.forward_with_cache(
                            torch.tensor([[toks[-1]]], dtype=torch.long, device=self.device),
                            past_kvs=kvs,
                            pos_offset=pos,
                        )
                    else:
                        x = torch.tensor([(prompt_ids + toks)[-ctx:]], dtype=torch.long, device=self.device)
                        step_logits_t = self.lm(x)
                        new_kvs, new_pos = None, pos + 1
                    sl = step_logits_t.reshape(-1, step_logits_t.shape[-1])[-1].float()
                    for nxt, lp in self._top_next_candidates(sl, toks, beam_size, srcs_low, srcs_bytes_low, has_prev_ctx=has_prev_ctx):
                        ended = (nxt == self.inp.end)
                        new_toks = toks if ended else (toks + [nxt])
                        new_cum = cum_lp + lp
                        norm_sc = new_cum / float(max(1, len(new_toks)))
                        proposals.append((norm_sc, new_cum, ended or (new_pos >= ctx), new_toks, new_kvs, new_pos))
                proposals.sort(key=lambda item: item[0], reverse=True)
                next_active: list[tuple[float, list[int], Any, int]] = []
                for norm_sc, cum_lp, ended, new_toks, new_kvs, new_pos in proposals:
                    if ended:
                        finished.append((cum_lp, new_toks))
                    elif len(next_active) < beam_size:
                        next_active.append((cum_lp, new_toks, new_kvs, new_pos))
                active = next_active

        all_cands: list[tuple[float, list[int]]] = list(finished) + [(lp, toks) for lp, toks, _, _ in active]
        all_cands.sort(key=lambda it: it[0] / float(max(1, len(it[1]))), reverse=True)
        seen: set[tuple[int, ...]] = set()
        out_seqs: list[list[int]] = []
        for _, toks in all_cands:
            key_t = tuple(toks)
            if key_t not in seen:
                seen.add(key_t)
                out_seqs.append(toks)
        return out_seqs

    @torch.no_grad()
    def extract(self, sentence: str, prev: str = "", *, roster: Sequence[str] | None = None) -> list[dict[str, Any]]:
        roster_key = tuple(str(r).strip().casefold() for r in roster if r and str(r).strip()) if roster else ()
        key = (
            bool(self.constrain_subject_span),
            bool(self.constrain_v4_schema),
            bool(self.resolve_contradiction_beam),
            roster_key,
            prev.strip(),
            sentence.strip(),
        )
        if key in self._cache:
            return [dict(f) for f in self._cache[key]]
        use_roster_arg = bool(self.use_roster or self.constrain_subject_span or roster_key)
        parse_fn = parse_lines_v5_stage1 if self.version == 5 else parse_lines
        out = self._decode_raw(sentence, prev, roster=roster) if use_roster_arg else self._decode_raw(sentence, prev)
        facts = parse_fn(self.vocab.decode(out)) if out else []
        used_prev = prev
        if not facts and out and prev.strip() and self.version >= 4:
            # Non-empty generation failed strict syntax parsing -> retry without prev-sentence bias
            out2 = self._decode_raw(sentence, "", roster=roster) if use_roster_arg else self._decode_raw(sentence, "")
            facts = parse_fn(self.vocab.decode(out2)) if out2 else []
            used_prev = ""
        if self.resolve_contradiction_beam and facts and _has_self_contradiction(facts):
            self.beam_contradiction_triggers += 1
            cands = (
                self._decode_beam_candidates(sentence, used_prev, roster=roster, beam_size=6)
                if use_roster_arg
                else self._decode_beam_candidates(sentence, used_prev, beam_size=6)
            )
            valid_cands: list[tuple[int, list[dict[str, Any]]]] = []
            for rank_idx, cand in enumerate(cands):
                cand_facts = parse_fn(self.vocab.decode(cand)) if cand else []
                if cand_facts and not _has_self_contradiction(cand_facts) and not _has_duplicate_facts(cand_facts):
                    valid_cands.append((rank_idx, cand_facts))
            if valid_cands:
                _, best_facts = max(
                    valid_cands,
                    key=lambda item: _beam_candidate_quality_key(item[1], sentence, item[0]),
                )
                facts = best_facts
                self.beam_contradiction_resolved += 1
        self._cache[key] = facts
        return [dict(f) for f in facts]


def reading_lm_loss(lm: nn.Module, adapter: LoRAAdapter, seqs: list[tuple[list[int], list[int]]], device: torch.device,
                    amp_dtype: torch.dtype | None = None, *, reduction: str = "mean") -> torch.Tensor | tuple[torch.Tensor, int]:
    """Teacher-forced loss on the target part only. `seqs` = [(prompt_ids, target_ids)] (right padded)."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction: {reduction!r}")
    full = [p + t for p, t in seqs]
    T = max(len(s) for s in full)
    x = torch.zeros((len(full), T), dtype=torch.long, device=device)
    m = torch.zeros((len(full), T), dtype=torch.bool, device=device)
    for i, ((p, t), s) in enumerate(zip(seqs, full)):
        x[i, : len(s)] = torch.tensor(s, device=device)
        m[i, len(p) : len(s)] = True  # predict the target tokens (and the end marker)
    with adapter.active(lm), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None and device.type == "cuda"):
        logits = lm(x[:, :-1])
    tgt = x[:, 1:]
    mask = m[:, 1:]
    if reduction == "sum":
        return F.cross_entropy(logits.float()[mask], tgt[mask], reduction="sum"), int(mask.sum().item())
    return F.cross_entropy(logits.float()[mask], tgt[mask])


def save_reading_extractor(path: Any, adapter: LoRAAdapter, extra: dict | None = None) -> None:
    torch.save({"kind": "reading_extractor_lora", "adapter_config": adapter.config(), "adapter_state": adapter.state_dict(),
                "extra": extra or {}}, path)


def load_reading_extractor(
    path: Any,
    lm: nn.Module,
    vocab: Any,
    device: torch.device,
    *,
    constrain_subject_span: bool | None = None,
    constrain_v4_schema: bool | None = None,
    use_roster: bool | None = None,
    resolve_contradiction_beam: bool = False,
) -> ReadingExtractor:
    blob = torch.load(path, map_location=device, weights_only=True)
    ac = blob["adapter_config"]
    extra = blob.get("extra") or {}
    version = int(extra.get("version", 3))
    constrain = bool(extra.get("constrain_subject_span", False)) if constrain_subject_span is None else bool(constrain_subject_span)
    use_r = bool(extra.get("use_roster", version == 5)) if use_roster is None else bool(use_roster)
    adapter = LoRAAdapter(lm, ac["layers"], r=ac["r"], alpha=ac["alpha"], dropout=ac["dropout"], targets=ac["targets"])
    adapter.load_state_dict(blob["adapter_state"])
    return ReadingExtractor(
        lm,
        vocab,
        adapter,
        device,
        version=version,
        constrain_subject_span=constrain,
        constrain_v4_schema=constrain_v4_schema,
        use_roster=use_r,
        resolve_contradiction_beam=bool(resolve_contradiction_beam),
    )
