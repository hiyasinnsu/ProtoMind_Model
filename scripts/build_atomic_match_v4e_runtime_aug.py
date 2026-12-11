"""Build Step 2A runtime-format + individual-equivariance data (`atomic_match_v4e_runtime_aug.jsonl`).

Pure deterministic + self-extracted (ReadingExtractor v4s_c3, greedy) augmentation from existing
non-frozen training/dev v4 families (`atomic_match_v4_raw`..`v4d_verified`). Zero external LLM calls.

Intentional design note: Runtime clauses in both JA and EN use the bare `f"{subj} {pred}"`
format (no question auxiliaries/punctuation) because `unified_agent.py` passes `f"{canon_subj} {obj}"`
verbatim to `AtomicMatcher` at runtime when `is_v4=True`.

Guarantees enforced via runtime assertions:
- P0-1: Existing `held()` membership and frozen `dev_adapt` `(item_id, clause)` set are 100% invariant;
  self-extracted clauses are restricted to non-modified polarity-preserving fields, gated by both
  character-bigram precision (`>= 0.78`) and recall (`>= 0.65`), and purged of any within-row `text_key`
  gold conflicts (`0` conflicts asserted).
- P1-2: Zero synthetic `variant` cloning (`det_variant`, `det_ent_variant`, `v4s_c3_var_clone` removed);
  `atoms["variant"]` from source rows is preserved only with verified `variant_is_same`.
- Zero overlap with `small_world_train`/`val`/`val2` names or `FORBIDDEN_SUBSTRINGS` (never reads sealed `sw_val3` or `meta_eval_v1`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_atomic_match_data import FORBIDDEN_SUBSTRINGS, contains_forbidden  # noqa: E402
from scripts.build_cross_v4_data import ENTAILED_FIELDS, RELATED_FIELDS, SAME_FIELDS, text_key  # noqa: E402
from scripts.train_atomic_matcher import (  # noqa: E402
    _is_dev,
    assign_families,
    build_pairs,
    clause_sources,
    family_of,
    load_extra_raw,
    load_items,
    load_v3b_forms,
    protect_known_answers,
    subject_keys,
    sync_pair_families,
    v4_items_and_pairs,
)
from scripts.train_cross_matcher import (  # noqa: E402
    CONTRAST,
    CONTRAST_FIELDS,
    RAW,
    frozen_families,
    load_frozen_dev,
    partition_adapt_dev,
)

V4_SOURCES = (
    ROOT / "data_jpn_v2" / "atomic_match_v4_raw.jsonl",
    ROOT / "data_jpn_v2" / "atomic_match_v4b_raw.jsonl",
    ROOT / "data_jpn_v2" / "atomic_match_v4c_raw.jsonl",
    ROOT / "data_jpn_v2" / "atomic_match_v4d_verified.jsonl",
)
OUT_PATH = ROOT / "data_jpn_v2" / "atomic_match_v4e_runtime_aug.jsonl"
AUDIT_PATH = ROOT / "runs" / "cross_matcher_v4_iter5" / "v4e_build_audit.json"
FROZEN_DEV = ROOT / "runs" / "cross_matcher_v4" / "frozen_orig_dev.json"
V3B_FORMS = ROOT / "runs" / "cross_matcher_v4" / "v3b_forms.json"
DEFAULT_READER = ROOT / "runs" / "reading_extractor_v4s_c3" / "ckpt_step_2799.pt"
DEFAULT_PM_DIR = ROOT / "runs" / "stage8_pm_v7_2_s2c"
ADAPT_PREFIXES = ("cv4g", "cv4h", "cv4c")

QUERY_EXTRACT_FIELDS = frozenset({"same_q", "entailed_q", "related_same_q", "other_prop_q"})
AFFIRMED_EXTRACT_FIELDS = frozenset({"entailed_s"})
SUBSTITUTE_FIELDS = frozenset(
    {
        "same_q",
        "entailed_q",
        "entailed_s",
        "detail_negated_s",
        "coarse_negated_s",
        "core_exclusive_q",
        "core_exclusive_s",
        "modifier_exclusive_q",
        "extra_detail_q",
        "unrelated_q",
        "other_prop_q",
    }
)

_PUNCT_TRANS = str.maketrans({ch: " " for ch in "？?。.,、!！「」\"'()[]:;：；"})
_EN_AUX_RE = re.compile(r"^(?:does|do|is|are|can|will|has|have)\s+(?:(?:a|an|the)\s+)?")
_JA_PARTICLES = ("は", "が", "に", "も", "の")


def _norm_txt(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(s or "")).lower().split())


def _norm_content(s: str) -> str:
    return " ".join(_norm_txt(s).translate(_PUNCT_TRANS).split())


def _strip_subject_for_recall(clause_text: str, subj: str, lang: str = "") -> str:
    """Normalize clause_text, strip first occurrence of `subj` and language-minimal scaffolding."""
    c_norm = _norm_txt(clause_text)
    s_norm = _norm_txt(subj)
    at_start = False
    if s_norm and s_norm in c_norm:
        pos = c_norm.find(s_norm)
        at_start = pos == 0
        c_norm = (c_norm[:pos] + " " + c_norm[pos + len(s_norm) :]).strip()
    rem = _norm_content(c_norm)
    lg = (lang or "").strip().lower()
    if lg == "en" or (not lg and rem.isascii()):
        rem = _EN_AUX_RE.sub("", rem, count=1).strip()
    elif lg == "ja" or (not lg and not rem.isascii()):
        if at_start and rem and rem[0] in _JA_PARTICLES:
            rem = rem[1:].strip()
    return rem


def bigram_precision(obj: str, source_clause: str) -> float:
    """Character-bigram multiset precision of `obj` inside `source_clause` (language-agnostic)."""
    o = _norm_txt(obj)
    c = _norm_txt(source_clause)
    if len(o) < 2:
        return 1.0 if (o and o in c) else 0.0
    o_bg = Counter(o[i : i + 2] for i in range(len(o) - 1))
    c_bg = Counter(c[i : i + 2] for i in range(len(c) - 1))
    hits = sum(min(cnt, c_bg[bg]) for bg, cnt in o_bg.items())
    return hits / max(1, sum(o_bg.values()))


def bigram_recall(obj: str, ref_no_subj: str) -> float:
    """Character-bigram multiset recall of `ref_no_subj` covered by `obj` (language-agnostic)."""
    o = _norm_content(obj)
    r = _norm_content(ref_no_subj)
    if len(r) < 2:
        return 1.0 if (r and r in o) else 0.0
    o_bg = Counter(o[i : i + 2] for i in range(len(o) - 1))
    r_bg = Counter(r[i : i + 2] for i in range(len(r) - 1))
    hits = sum(min(cnt, o_bg[bg]) for bg, cnt in r_bg.items())
    return hits / max(1, sum(r_bg.values()))


def verify_variant_is_same(row: dict[str, Any]) -> bool:
    """P0-3: Only label `variant` as SAME when `same_q` uniformly marks `main=same` and `variant=same`."""
    atoms = row.get("atoms") or {}
    if "variant" not in atoms or "main" not in atoms:
        return False
    main_s = str(atoms["main"][0]).strip().lower()
    var_s = str(atoms["variant"][0]).strip().lower()
    if not var_s or var_s == main_s:
        return False
    same_qs = [c for c in row.get("clauses", ()) if c.get("field") == "same_q"]
    return bool(same_qs) and all(
        c["gold"].get("main") == "same" and c["gold"].get("variant") == "same" for c in same_qs
    )


def check_v4s_fidelity(
    *,
    facts: list[dict[str, Any]],
    field: str,
    clause_text: str,
    atoms: dict[str, tuple[str, str]],
    variant_is_same: bool = False,
    lang: str = "",
) -> tuple[bool, str, str, str]:
    """P0-1/P0-2 gate for self-extracted runtime clauses (`(ok, reason, norm_subj, clean_obj)`)."""
    del variant_is_same  # self-extraction strictly forbids synthetic variant subjects
    if len(facts) != 1:
        return False, f"n_facts_{len(facts)}", "", ""
    f = facts[0]
    act = str(f.get("act", "")).strip()
    rel = str(f.get("relation", "")).strip()
    pol = int(f.get("polarity", 0))
    if rel != "property":
        return False, "not_property", "", ""
    if field in QUERY_EXTRACT_FIELDS:
        if act != "Q" or pol != 0:
            return False, "bad_query_act_or_pol", "", ""
    elif field in AFFIRMED_EXTRACT_FIELDS:
        if act != "A" or pol != 1:
            return False, "bad_stmt_act_or_pol", "", ""
    else:
        return False, "disallowed_field", "", ""

    subj = " ".join(str(f.get("subject", "")).split()).strip()
    obj = " ".join(str(f.get("object", "")).split()).strip()
    if not subj or not obj or subj == "-" or obj == "-":
        return False, "empty_subj_or_obj", "", ""
    if subj.casefold() == obj.casefold():
        return False, "subj_eq_obj", "", ""

    main_s = atoms["main"][0].strip()
    rel_s = atoms["related"][0].strip() if "related" in atoms else ""
    allowed_subjs = {rel_s.casefold()} if field == "related_same_q" else {main_s.casefold()}
    if subj.casefold() not in allowed_subjs:
        return False, "subject_mismatch", "", ""

    if field == "related_same_q":
        ref_pred = atoms["related"][1]
    elif field == "other_prop_q" and "other_prop" in atoms:
        ref_pred = atoms["other_prop"][1]
    elif field in ENTAILED_FIELDS:
        ref_pred = atoms["coarse"][1]
    else:
        ref_pred = atoms["main"][1]
    min_len = max(3, int(0.40 * len(ref_pred.strip())))
    if len(obj) < min_len:
        return False, "obj_too_short", "", ""
    if bigram_precision(obj, clause_text) < 0.78:
        return False, "low_bigram_precision", "", ""
    ref_no_subj = _strip_subject_for_recall(clause_text, subj, lang)
    if bigram_recall(obj, ref_no_subj) < 0.65:
        return False, "low_bigram_recall", "", ""
    return True, "ok", subj.lower(), obj


def purge_within_row_gold_conflicts(
    clauses: list[dict[str, Any]],
    stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Drop ALL occurrences of any `text_key` that maps to >1 distinct gold label dict within a row."""
    golds_by_tk: dict[str, set[tuple[tuple[str, str], ...]]] = defaultdict(set)
    for c in clauses:
        g_sig = tuple(sorted((str(k), str(v)) for k, v in (c.get("gold") or {}).items()))
        golds_by_tk[text_key(c["text"])].add(g_sig)
    conflict_tks = {tk for tk, gs in golds_by_tk.items() if len(gs) > 1}
    if not conflict_tks:
        return clauses
    kept = [c for c in clauses if text_key(c["text"]) not in conflict_tks]
    if stats is not None:
        stats["within_row_gold_conflict_purged"] += len(clauses) - len(kept)
    return kept


def _is_cjk_kanji_or_katakana(ch: str) -> bool:
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF) or (0x30A0 <= o <= 0x30FF)


def replace_exact_subject_span(text: str, old_subj: str, new_subj: str) -> str | None:
    """Replace exact subject span in `text` cleanly (ASCII-letter & JA CJK/katakana boundary checked)."""
    if not text or not old_subj or not new_subj:
        return None
    low_t = text.lower()
    low_o = old_subj.strip().lower()
    pos = low_t.find(low_o)
    if pos < 0:
        return None
    is_ascii_word = all(ord(c) < 128 for c in low_o) and any("a" <= c <= "z" for c in low_o)
    while pos >= 0:
        end = pos + len(low_o)
        if is_ascii_word:
            left_ok = (pos == 0) or not (low_t[pos - 1].isascii() and low_t[pos - 1].isalnum())
            right_ok = (end >= len(low_t)) or not (low_t[end].isascii() and low_t[end].isalnum())
        else:
            left_ok = (pos == 0) or not _is_cjk_kanji_or_katakana(text[pos - 1])
            right_ok = (end >= len(text)) or not _is_cjk_kanji_or_katakana(text[end])
        if not (left_ok and right_ok):
            pos = low_t.find(low_o, pos + 1)
            continue
        if low_t.find(low_o, pos + 1) >= 0:
            # Ambiguous double occurrence — skip cleanly rather than guess.
            return None
        return text[:pos] + new_subj + text[end:]
    return None


def _collect_sw_forbidden_names() -> list[str]:
    names: set[str] = set()
    for fn in ("small_world_train.jsonl", "small_world_val.jsonl", "small_world_val2.jsonl"):
        p = ROOT / "data_jpn_v2" / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            for k in ("domain", "topic", "id"):
                val = str(d.get(k, "")).strip().lower()
                if len(val) >= 4 and not val.startswith(("sw_", "sw2_")):
                    names.add(val)
            forms = d.get("forms") or {}
            if isinstance(forms, dict):
                for v in forms.values():
                    if isinstance(v, str) and len(v.strip()) >= 3:
                        names.add(v.strip().lower())
                    elif isinstance(v, list):
                        for vv in v:
                            if len(str(vv).strip()) >= 3:
                                names.add(str(vv).strip().lower())
    return sorted(names)


class _IndAllocator:
    JA_PREFS = ("個体", "標本", "株", "試料", "観察体", "サンプル")
    EN_PREFS = ("specimen ", "sample ", "individual ", "unit ", "entry ", "entity ")
    CODE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

    def __init__(self, existing_subject_keys: set[str], seed: int = 20261250) -> None:
        self.used = set(existing_subject_keys)
        self.rng = random.Random(seed)

    def _rand_code(self, use_alpha: bool, lang: str) -> tuple[str, int]:
        num = self.rng.randint(10, 999)
        if use_alpha:
            ch = self.rng.choice(self.CODE_LETTERS)
            if lang == "en":
                ch = ch.lower()
            return f"{ch}{num}", num
        return f"{num}", num

    def alloc_pair(self, lang: str, want_dev: bool) -> tuple[str, str]:
        prefs = self.JA_PREFS if lang == "ja" else self.EN_PREFS
        while True:
            p1, p2 = self.rng.sample(prefs, 2)
            a1 = bool(self.rng.getrandbits(1))
            c1, n1 = self._rand_code(a1, lang)
            c2, n2 = self._rand_code(not a1, lang)
            if n1 == n2 or c1 == c2:
                continue
            i1 = f"{p1}{c1}"
            i2 = f"{p2}{c2}"
            k1 = "subj:" + text_key(i1)
            k2 = "subj:" + text_key(i2)
            if k1 == k2 or k1 in self.used or k2 in self.used:
                continue
            fam_id = min(k1, k2)
            if _is_dev(fam_id, 10) != want_dev:
                continue
            self.used.add(k1)
            self.used.add(k2)
            return i1, i2


def build_group_a_row(
    *,
    src_row: dict[str, Any],
    idx: int,
    extract_fn: Any | None,
    stats: dict[str, Any],
    cached_entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    atoms = {role: (str(sp[0]).strip(), str(sp[1]).strip()) for role, sp in src_row["atoms"].items()}
    main_s, main_p = atoms["main"]
    _, coarse_p = atoms["coarse"]
    rel_s, _ = atoms["related"]
    var_same = verify_variant_is_same(src_row)
    stats["group_a_variant_is_same" if var_same else "group_a_variant_not_same"] += 1

    roles = list(atoms.keys())
    same_gold = {r: ("unrelated" if r not in ("main", "variant") else ("same" if (r == "main" or var_same) else "unrelated")) for r in roles}
    ent_gold = {r: ("same" if r == "coarse" else ("entailed" if (r == "main" or (r == "variant" and var_same)) else "unrelated")) for r in roles}
    rel_gold = {r: ("same" if r == "related" else "unrelated") for r in roles}
    other_gold = {r: ("same" if r == "other_prop" else "unrelated") for r in roles}

    lg = src_row["lang"]
    clauses: list[dict[str, Any]] = []
    seen_rt: set[tuple[str, str]] = set()

    def _add_clause(field: str, text: str, gold: dict[str, str], source_tag: str) -> None:
        t_clean = " ".join(str(text).split()).strip()
        if not t_clean:
            return
        k = (field, text_key(t_clean))
        if k in seen_rt:
            return
        seen_rt.add(k)
        clauses.append({"text": t_clean, "field": field, "lang": lg, "gold": dict(gold), "aug_source": source_tag})

    # 1. Deterministic runtime clauses (0% label noise; intentionally bare f"{subj} {pred}" for JA & EN; no variant cloning)
    _add_clause("same_q", f"{main_s} {main_p}", same_gold, "det_main")
    _add_clause("entailed_q", f"{main_s} {coarse_p}", ent_gold, "det_ent_main")
    _add_clause("related_same_q", f"{rel_s} {main_p}", rel_gold, "det_related")
    if "other_prop" in atoms:
        _add_clause("other_prop_q", f"{main_s} {atoms['other_prop'][1]}", other_gold, "det_other")
    stats["det_clauses"] += len(clauses)

    # 2. P0-1/P0-2 Fidelity-gated self-extracted v4s_c3 runtime clauses (greedy; cache or live)
    allowed_fields = QUERY_EXTRACT_FIELDS | AFFIRMED_EXTRACT_FIELDS
    if cached_entries is not None:
        for ent in cached_entries:
            f_name = str(ent.get("field", ""))
            if f_name not in allowed_fields:
                stats["v4s_attempted"] += 1
                stats["v4s_rej_disallowed_field"] += 1
                continue
            if ent.get("lang", lg) != lg:
                continue
            stats["v4s_attempted"] += 1
            exp_subj = rel_s if f_name == "related_same_q" else main_s
            raw_txt = " ".join(str(ent.get("text", "")).split()).strip()
            pref_cf = exp_subj.strip().casefold() + " "
            if not raw_txt.casefold().startswith(pref_cf):
                stats["v4s_rej_subject_mismatch"] += 1
                continue
            subj_cand = raw_txt[: len(exp_subj.strip())]
            obj_cand = raw_txt[len(pref_cf) :].strip()
            cands = [sc for sc in src_row.get("clauses", ()) if sc.get("field") == f_name and sc.get("lang", lg) == lg]
            if not cands:
                stats["v4s_rej_no_source_clause"] += 1
                continue
            best_sc = max(
                cands,
                key=lambda sc: bigram_precision(obj_cand, sc["text"])
                + bigram_recall(obj_cand, _strip_subject_for_recall(sc["text"], subj_cand, lg)),
            )
            act = "Q" if f_name in QUERY_EXTRACT_FIELDS else "A"
            pol = 0 if f_name in QUERY_EXTRACT_FIELDS else 1
            ok, reason, subj_low, obj_clean = check_v4s_fidelity(
                facts=[{"act": act, "relation": "property", "subject": subj_cand, "object": obj_cand, "polarity": pol}],
                field=f_name,
                clause_text=best_sc["text"],
                atoms=atoms,
                variant_is_same=var_same,
                lang=lg,
            )
            if not ok:
                stats[f"v4s_rej_{reason}"] += 1
                continue
            stats["v4s_accepted"] += 1
            _add_clause(f_name, f"{subj_low} {obj_clean}", best_sc["gold"], "v4s_c3_greedy")
    elif extract_fn is not None:
        for sc in src_row.get("clauses", ()):
            f_name = str(sc.get("field", ""))
            if f_name not in allowed_fields:
                continue
            if sc.get("lang", lg) != lg:
                continue
            stats["v4s_attempted"] += 1
            facts = extract_fn(sc["text"])
            ok, reason, subj_low, obj_clean = check_v4s_fidelity(
                facts=facts,
                field=f_name,
                clause_text=sc["text"],
                atoms=atoms,
                variant_is_same=var_same,
                lang=lg,
            )
            if not ok:
                stats[f"v4s_rej_{reason}"] += 1
                continue
            stats["v4s_accepted"] += 1
            _add_clause(f_name, f"{subj_low} {obj_clean}", sc["gold"], "v4s_c3_greedy")

    clauses = purge_within_row_gold_conflicts(clauses, stats)
    out: dict[str, Any] = {
        "item_id": f"cv4e_rt_{idx:04d}",
        "source_item_id": src_row["item_id"],
        "lang": lg,
        "name_kind": "rt_aug",
        "atoms": {r: list(atoms[r]) for r in roles},
        "clauses": clauses,
    }
    if "atom_polarities" in src_row:
        out["atom_polarities"] = dict(src_row["atom_polarities"])
    return out


def build_group_b_row(
    *,
    src_row: dict[str, Any],
    idx: int,
    ind1: str,
    ind2: str,
    stats: dict[str, Any],
) -> dict[str, Any]:
    atoms_in = {role: (str(sp[0]).strip(), str(sp[1]).strip()) for role, sp in src_row["atoms"].items()}
    main_s, main_p = atoms_in["main"]
    _, coarse_p = atoms_in["coarse"]

    new_atoms: dict[str, list[str]] = {
        "main": [ind1, main_p],
        "coarse": [ind1, coarse_p],
        "related": [ind2, main_p],
    }
    if "other_prop" in atoms_in:
        new_atoms["other_prop"] = [ind1, atoms_in["other_prop"][1]]
    roles = list(new_atoms.keys())

    lg = src_row["lang"]
    clauses: list[dict[str, Any]] = []
    seen_b: set[tuple[str, str]] = set()

    def _add_b(field: str, text: str, gold: dict[str, str], source_tag: str) -> None:
        t_clean = " ".join(str(text).split()).strip()
        if not t_clean:
            return
        k = (field, text_key(t_clean))
        if k in seen_b:
            return
        seen_b.add(k)
        clauses.append({"text": t_clean, "field": field, "lang": lg, "gold": dict(gold), "aug_source": source_tag})

    # Runtime clauses for individual names (avoid exact overlap with train main_s)
    _add_b("same_q", f"{ind1} {main_p}", {r: ("same" if r == "main" else "unrelated") for r in roles}, "ind_rt_main")
    _add_b(
        "entailed_q",
        f"{ind1} {coarse_p}",
        {r: ("entailed" if r == "main" else ("same" if r == "coarse" else "unrelated")) for r in roles},
        "ind_rt_ent",
    )
    _add_b("related_same_q", f"{ind2} {main_p}", {r: ("same" if r == "related" else "unrelated") for r in roles}, "ind_rt_rel")
    if "other_prop" in new_atoms:
        _add_b(
            "other_prop_q",
            f"{ind1} {new_atoms['other_prop'][1]}",
            {r: ("same" if r == "other_prop" else "unrelated") for r in roles},
            "ind_rt_other",
        )

    # Full-sentence exact-span substitutions (only clean 1-span matches)
    made_rel_sent = False
    for sc in src_row.get("clauses", ()):
        f_name = str(sc.get("field", ""))
        if f_name not in SUBSTITUTE_FIELDS or sc.get("lang", lg) != lg:
            continue
        sub_txt = replace_exact_subject_span(sc["text"], main_s, ind1)
        if sub_txt is None:
            stats["group_b_span_skipped"] += 1
            continue
        g_clean = {r: sc["gold"][r] for r in roles}
        _add_b(f_name, sub_txt, g_clean, "ind_span_sub")
        stats["group_b_span_subs"] += 1
        if (not made_rel_sent) and f_name == "same_q":
            sub_rel = replace_exact_subject_span(sc["text"], main_s, ind2)
            if sub_rel is not None:
                _add_b("related_same_q", sub_rel, {r: ("same" if r == "related" else "unrelated") for r in roles}, "ind_span_rel")
                made_rel_sent = True

    clauses = purge_within_row_gold_conflicts(clauses, stats)
    return {
        "item_id": f"cv4e_ind_{idx:04d}",
        "source_item_id": src_row["item_id"],
        "lang": lg,
        "name_kind": "individual",
        "atoms": new_atoms,
        "clauses": clauses,
    }


def _assert_v4e_integrity(v4e_rows: list[dict[str, Any]], audit: dict[str, Any]) -> None:
    """Verify P0-1 split invariance, 0 within-row conflicts, zero train->dev leak, zero forbidden substrings."""
    # 0. P0-1: Zero within-row text_key gold conflicts
    within_conflicts = 0
    aug_src_by_key: dict[tuple[str, str], str] = {}
    for r in v4e_rows:
        golds_by_tk: dict[str, set[tuple[tuple[str, str], ...]]] = defaultdict(set)
        for c in r.get("clauses", ()):
            tk = text_key(c["text"])
            golds_by_tk[tk].add(tuple(sorted((str(k), str(v)) for k, v in (c.get("gold") or {}).items())))
            aug_src_by_key[(r["item_id"], tk)] = str(c.get("aug_source", "unknown"))
        within_conflicts += sum(1 for gs in golds_by_tk.values() if len(gs) > 1)
    assert within_conflicts == 0, f"P0-1 violation: {within_conflicts} within-row gold conflicts in v4e_rows"

    old_items = load_items(RAW)
    extra = {r["item_id"]: r for r in load_items(CONTRAST)}
    for it in old_items:
        for f in CONTRAST_FIELDS:
            it[f] = extra.get(it["item_id"], {}).get(f, [])
    base_v4_rows = load_extra_raw(",".join(str(p) for p in V4_SOURCES), {it["item_id"] for it in old_items})
    base_v4_items, base_v4_pairs, _ = v4_items_and_pairs(base_v4_rows)
    base_all_items = old_items + base_v4_items
    assign_families(base_all_items, "subject")
    sync_pair_families(base_v4_pairs, base_all_items)

    frozen = load_frozen_dev(FROZEN_DEV, "")
    frozen_fams = frozen_families(frozen, base_all_items, clause_sources(old_items))

    def _held_map(items_list: list[dict[str, Any]]) -> dict[str, bool]:
        return {
            it["item_id"]: (_is_dev(family_of(it), 10) or family_of(it) in frozen_fams)
            for it in items_list
        }

    base_held = _held_map(base_all_items)
    base_dev_adapt_all = [p for p in base_v4_pairs if _is_dev(family_of(p), 10)]
    base_dev_adapt, _, _ = partition_adapt_dev(base_dev_adapt_all, [it for it in base_all_items if _is_dev(family_of(it), 10)], ADAPT_PREFIXES)
    base_dev_adapt_keys = {(p["item_id"], text_key(p["clause"])) for p in base_dev_adapt}

    # Now append v4e_rows and re-run the exact train_cross_matcher pipeline
    old_items_2 = load_items(RAW)
    extra_2 = {r["item_id"]: r for r in load_items(CONTRAST)}
    for it in old_items_2:
        for f in CONTRAST_FIELDS:
            it[f] = extra_2.get(it["item_id"], {}).get(f, [])
    all_v4_rows = base_v4_rows + v4e_rows
    v4_ids = {it["item_id"] for it in old_items_2}
    for r in v4e_rows:
        assert r["item_id"] not in v4_ids
        v4_ids.add(r["item_id"])
    all_v4_items, all_v4_pairs, all_v4_forms = v4_items_and_pairs(all_v4_rows)
    after_all_items = old_items_2 + all_v4_items
    assign_families(after_all_items, "subject")
    sync_pair_families(all_v4_pairs, after_all_items)

    # 1. P0-1: frozen_fams and existing item held() MUST be 100% invariant
    frozen_fams_after = frozen_families(frozen, after_all_items, clause_sources(old_items_2))
    assert frozen_fams_after == frozen_fams, "frozen_families changed after adding v4e!"
    after_held = _held_map(after_all_items)
    for iid, was_held in base_held.items():
        assert after_held[iid] == was_held, f"P0-1 violation: held() shifted for existing item {iid}"

    # 2. P0-1: frozen dev_adapt `(item_id, clause)` MUST be 100% invariant
    after_dev_adapt_all = [p for p in all_v4_pairs if _is_dev(family_of(p), 10)]
    after_dev_adapt, _, after_dev_adapt_new = partition_adapt_dev(
        after_dev_adapt_all,
        [it for it in after_all_items if _is_dev(family_of(it), 10)],
        ADAPT_PREFIXES,
    )
    after_dev_adapt_keys = {(p["item_id"], text_key(p["clause"])) for p in after_dev_adapt}
    assert after_dev_adapt_keys == base_dev_adapt_keys, "P0-1 violation: frozen dev_adapt keys changed!"

    # 3. Verify zero leakage into train after train_cross_matcher dedup + protect_known_answers
    v3b = load_v3b_forms(str(V3B_FORMS))
    old_pairs = build_pairs(old_items_2, {}, 20261250, extra_forms=v3b, partition=lambda it: after_held[it["item_id"]])
    all_pairs = old_pairs + all_v4_pairs
    devset = [p for p in all_pairs if _is_dev(family_of(p), 10) and not p.get("gold_atoms")]
    dev_orig = [p for p in devset if p["field"] not in CONTRAST_FIELDS]
    dev_clauses = {text_key(p["clause"]) for p in dev_orig + devset + after_dev_adapt_all}
    dedup_removed = [p for p in all_pairs if not after_held[p["item_id"]] and text_key(p["clause"]) in dev_clauses]
    train_pairs = [p for p in all_pairs if not after_held[p["item_id"]] and text_key(p["clause"]) not in dev_clauses]
    forms = {
        it["item_id"]: all_v4_forms.get(it["item_id"]) or ([(it["subject"].strip(), it["predicate"].strip())] + list(v3b.get(it["item_id"], [])))
        for it in after_all_items
    }
    train_items = [it for it in after_all_items if not after_held[it["item_id"]]]
    train_protected = protect_known_answers(train_pairs, train_items, forms)
    # P1: verify asked_subjects for every cv4e_rt variant same pair includes main surface
    for p in train_protected:
        if str(p.get("item_id", "")).startswith("cv4e_rt_") and p.get("role") == "variant" and p["label"] == 0:
            main_s = text_key(p["atoms_by_role"]["main"][0])
            assert main_s in p["asked_subjects"], f"Missing main surface alias in protect_known_answers for {p['item_id']}"

    # 4. Forbidden check (base FORBIDDEN_SUBSTRINGS + sw_train/val/val2)
    sw_names = _collect_sw_forbidden_names()
    for r in v4e_rows:
        dump_l = json.dumps(r, ensure_ascii=False).lower()
        assert not contains_forbidden(dump_l), f"FORBIDDEN_SUBSTRINGS hit in {r['item_id']}"
        for sw_nm in sw_names:
            for sp in r["atoms"].values():
                assert text_key(sp[0]) != sw_nm, f"sw domain collision in atom subject: {sp[0]} ({r['item_id']})"

    cv4e_tr_pairs = [p for p in train_protected if str(p["item_id"]).startswith("cv4e_")]
    cv4e_tr_by_src = Counter(
        aug_src_by_key.get((p["item_id"], text_key(p["clause"])), "unknown")
        for p in cv4e_tr_pairs
    )
    cv4e_dv_pairs = [p for p in after_dev_adapt_new if str(p["item_id"]).startswith("cv4e_")]
    cv4e_dv_by_src = Counter(
        aug_src_by_key.get((p["item_id"], text_key(p["clause"])), "unknown")
        for p in cv4e_dv_pairs
    )

    audit["integrity"] = {
        "within_row_gold_conflicts": within_conflicts,
        "frozen_dev_adapt_pairs": len(after_dev_adapt),
        "dev_adapt_new_pairs": len(after_dev_adapt_new),
        "cv4e_dev_adapt_new_pairs": len(cv4e_dv_pairs),
        "train_pairs_total": len(train_protected),
        "cv4e_train_pairs": len(cv4e_tr_pairs),
        "cv4e_train_share": round(len(cv4e_tr_pairs) / max(1, len(train_protected)), 4),
        "cv4e_train_pairs_by_aug_source": dict(sorted(cv4e_tr_by_src.items())),
        "cv4e_dev_adapt_new_by_aug_source": dict(sorted(cv4e_dv_by_src.items())),
        "dev_clause_dedup_removed": len(dedup_removed),
        "base_held_invariant": True,
        "base_dev_adapt_invariant": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261250)
    ap.add_argument("--group-a-per-lang", type=int, default=120, help="non-held train rows per language for Group A")
    ap.add_argument("--group-b-train-per-lang", type=int, default=80, help="non-held train rows per language for Group B")
    ap.add_argument("--group-b-dev-per-lang", type=int, default=10, help="held dev rows per language for Group B")
    ap.add_argument("--no-v4s-extract", action="store_true", help="skip reading_extractor_v4s_c3 (smoke/unit mode)")
    ap.add_argument("--v4s-cache", default="", help="JSONL cache of prior v4s_c3_greedy extractions (rebuilds in seconds on CPU)")
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--audit", default=str(AUDIT_PATH))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    old_items = load_items(RAW)
    base_v4_rows = load_extra_raw(",".join(str(p) for p in V4_SOURCES), {it["item_id"] for it in old_items})
    base_v4_items, _, _ = v4_items_and_pairs(base_v4_rows)
    all_items = old_items + base_v4_items
    assign_families(all_items, "subject")
    frozen = load_frozen_dev(FROZEN_DEV, "")
    frozen_fams = frozen_families(frozen, all_items, clause_sources(old_items))
    item_by_id = {it["item_id"]: it for it in all_items}
    existing_subj_keys = {k for it in all_items for k in subject_keys(it)}

    # Partition non-frozen base_v4_rows by (held/dev, lang), checking required atom roles
    ga_train_pool: dict[str, list[dict[str, Any]]] = {"ja": [], "en": []}
    ga_dev_rows: list[dict[str, Any]] = []
    for r in base_v4_rows:
        it = item_by_id[r["item_id"]]
        fid = family_of(it)
        if fid in frozen_fams:
            continue
        atoms = r.get("atoms") or {}
        if not all(k in atoms for k in ("main", "coarse", "variant", "related")):
            continue
        if _is_dev(fid, 10):
            ga_dev_rows.append(r)
        else:
            ga_train_pool[r["lang"]].append(r)

    ga_rows_selected: list[dict[str, Any]] = list(ga_dev_rows)
    for lg in ("ja", "en"):
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for r in ga_train_pool[lg]:
            by_fam.setdefault(family_of(item_by_id[r["item_id"]]), []).append(r)
        fam_picks = [rng.choice(rs) for rs in by_fam.values()]
        rng.shuffle(fam_picks)
        chosen = fam_picks[: min(args.group_a_per_lang, len(fam_picks))]
        if len(chosen) < args.group_a_per_lang:
            used_ids = {c["item_id"] for c in chosen}
            rem = [r for r in ga_train_pool[lg] if r["item_id"] not in used_ids]
            rng.shuffle(rem)
            chosen.extend(rem[: args.group_a_per_lang - len(chosen)])
        ga_rows_selected.extend(chosen)

    # Optional greedy v4s_c3 loader or CPU JSONL cache
    cache_by_src: dict[str, list[dict[str, Any]]] | None = None
    extract_fn = None
    agent = None
    if not args.no_v4s_extract:
        if args.v4s_cache:
            cache_by_src = defaultdict(list)
            for ln in Path(args.v4s_cache).read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                d = json.loads(ln)
                cache_by_src[str(d["source_item_id"])].append(d)
        else:
            import torch
            from models.unified_agent import UnifiedProtoMindChat

            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            agent = UnifiedProtoMindChat.load(DEFAULT_PM_DIR, device=dev)
            agent.attach_reading_extractor(
                DEFAULT_READER,
                resolve_contradiction_beam=False,
                constrain_subject_span=False,
            )
            extract_fn = agent.reading_extractor.extract

    stats: dict[str, Any] = Counter()
    v4e_rows: list[dict[str, Any]] = []
    for i, src in enumerate(ga_rows_selected):
        c_ents = cache_by_src.get(src["item_id"], []) if cache_by_src is not None else None
        v4e_rows.append(
            build_group_a_row(src_row=src, idx=i, extract_fn=extract_fn, stats=stats, cached_entries=c_ents)
        )

    if agent is not None:
        del agent
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Group B: pick distinct rows with span-substitutable clauses
    used_ga_ids = {r["item_id"] for r in ga_rows_selected}
    allocator = _IndAllocator(existing_subj_keys)
    gb_selected: list[tuple[dict[str, Any], bool]] = []
    for lg in ("ja", "en"):
        tr_cand = [
            r for r in ga_train_pool[lg]
            if r["item_id"] not in used_ga_ids
            and any(replace_exact_subject_span(sc["text"], r["atoms"]["main"][0], "X") is not None for sc in r["clauses"] if sc["field"] == "same_q")
        ]
        if len(tr_cand) < args.group_b_train_per_lang:
            extra_tr = [r for r in ga_train_pool[lg] if r["item_id"] not in {x["item_id"] for x in tr_cand}]
            tr_cand.extend(extra_tr)
        rng.shuffle(tr_cand)
        for r in tr_cand[: args.group_b_train_per_lang]:
            gb_selected.append((r, False))

        dv_cand = [
            r for r in ga_dev_rows
            if r["lang"] == lg
            and any(replace_exact_subject_span(sc["text"], r["atoms"]["main"][0], "X") is not None for sc in r["clauses"] if sc["field"] == "same_q")
        ]
        rng.shuffle(dv_cand)
        for r in dv_cand[: args.group_b_dev_per_lang]:
            gb_selected.append((r, True))

    for i, (src, want_dev) in enumerate(gb_selected):
        i1, i2 = allocator.alloc_pair(src["lang"], want_dev)
        v4e_rows.append(build_group_b_row(src_row=src, idx=i, ind1=i1, ind2=i2, stats=stats))

    audit: dict[str, Any] = {
        "n_rows": len(v4e_rows),
        "n_group_a": len(ga_rows_selected),
        "n_group_b": len(gb_selected),
        "by_lang": dict(Counter(r["lang"] for r in v4e_rows)),
        "total_clauses": sum(len(r["clauses"]) for r in v4e_rows),
        "aug_sources": dict(Counter(c["aug_source"] for r in v4e_rows for c in r["clauses"])),
        "stats": dict(sorted(stats.items())),
    }
    _assert_v4e_integrity(v4e_rows, audit)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v4e_rows), encoding="utf-8")

    audit_p = Path(args.audit)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
