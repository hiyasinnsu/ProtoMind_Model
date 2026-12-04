"""Stage 2A unsupervised language-statistics builder (`lang_stats_v7_2.json`).

Fits Japanese and English `UnsupervisedLanguageStats` strictly from balanced
natural dialogue and open educational prose corpora (zero template generation,
zero hand-coded negation lists, explicit zero-leakage assertion across
practice 4 + diverse_prose 6 + holdout v7.2 8 domains), and stages
`runs/stage8_pm_v7_2_s2a`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.char_lm import DOC_SEP, TURN_A, TURN_B  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.unified_agent import UnsupervisedLanguageStats  # noqa: E402

FORBIDDEN_DOMAIN_TERMS = (
    # Practice 4 domains
    "penguin", "seal", "platypus", "cactus", "cacti",
    "ペンギン", "アザラシ", "カモノハシ", "サボテン",
    # Diverse prose 6 domains
    "tardigrade", "gecko", "venus flytrap", "flytrap", "axolotl", "quartz", "dolphin",
    "クマムシ", "ヤモリ", "ハエトリグサ", "ウーパールーパー", "クォーツ", "水晶", "イルカ",
    # Holdout v7.2 8 domains
    "lumina", "zephyr", "vortex", "misttree", "mist tree", "solaris", "solarite",
    "nebulid", "nebula", "coraldrake", "amberfung",
    "ルミナ", "ゼファー", "ヴォルテックス", "ミスト樹", "ソラリス", "ネビュラ", "コーラル竜", "アンバー菌",
)


def _load_all_forbidden_terms() -> tuple[str, ...]:
    terms = set(FORBIDDEN_DOMAIN_TERMS)
    holdout_p = ROOT / "analysis" / "holdout_internal_v72.json"
    if holdout_p.exists():
        data = json.loads(holdout_p.read_text(encoding="utf-8"))
        for dom in data.get("domains", []):
            dom_name = str(dom.get("domain", "")).strip().lower()
            for part in dom_name.replace("_", " ").split():
                if len(part) >= 4:
                    terms.add(part)
    return tuple(sorted(terms))


ACTIVE_FORBIDDEN_TERMS = _load_all_forbidden_terms()


def _is_clean_text(txt: str) -> bool:
    low = txt.lower()
    return bool(txt) and not any(term in low for term in ACTIVE_FORBIDDEN_TERMS)


def _clean_special(txt: str) -> str:
    return (
        txt.replace(DOC_SEP, " ")
        .replace(TURN_A, " ")
        .replace(TURN_B, " ")
        .replace("<pad>", " ")
        .strip()
    )


def _load_bin_lines(
    bin_path: Path,
    tok: MinimalSubstitutionTokenizer,
    *,
    count: int,
    max_lines: int,
    filter_counter: list[int] | None = None,
) -> list[str]:
    if not bin_path.exists():
        return []
    ids = np.fromfile(bin_path, dtype=np.uint16, count=count).tolist()
    decoded = tok.decode(ids)
    lines: list[str] = []
    for raw_doc in decoded.split(DOC_SEP):
        for ln in raw_doc.splitlines():
            clean = _clean_special(ln)
            if 6 <= len(clean) <= 400:
                if not _is_clean_text(clean):
                    if filter_counter is not None:
                        filter_counter[0] += 1
                    continue
                lines.append(clean)
                if len(lines) >= max_lines:
                    return lines
    return lines


def _interleave_grouped_rows(groups: list[list[dict]], *, block_size: int = 200) -> list[dict]:
    """Round-robin interleave multi-source blocks so every corpus hits early fit() windows without splitting dialogues."""
    out: list[dict] = []
    offsets = [0] * len(groups)
    active = True
    while active:
        active = False
        for gi, grp in enumerate(groups):
            off = offsets[gi]
            if off >= len(grp):
                continue
            active = True
            end = min(len(grp), off + block_size)
            # Keep same doc_id together across block boundary
            last_did = grp[end - 1].get("doc_id")
            if last_did is not None:
                while end < len(grp) and grp[end].get("doc_id") == last_did:
                    end += 1
            out.extend(grp[off:end])
            offsets[gi] = end
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit Stage 2A bilingual UnsupervisedLanguageStats purely from natural corpora.")
    ap.add_argument("--base-dir", default="runs/stage6_pm_v7_0_final")
    ap.add_argument("--out-stats", default="data_jpn_v2/lang_stats_v7_2.json")
    ap.add_argument("--out-agent-dir", default="runs/stage8_pm_v7_2_s2a")
    args = ap.parse_args()

    t0 = time.time()
    base_dir = ROOT / args.base_dir
    data_dir = ROOT / "data_jpn_v2"
    open_dir = ROOT / "data_open_v1"

    tok = MinimalSubstitutionTokenizer.load(base_dir / "dynamic_unit_tokenizer.json")
    tree_path = ROOT / "runs" / "first_step" / "branching_tree_f24_dev_all.json"
    tree = GrowingUnitTree.load(tree_path) if tree_path.exists() else None

    filtered_ja = [0]
    filtered_en = [0]

    # --- 1. Balanced Natural Japanese corpora (dialogues + prose interleaved, zero synthetic templates) ---
    ja_prose_lines = _load_bin_lines(open_dir / "fw2_edu_ja_val.bin", tok, count=600000, max_lines=8000, filter_counter=filtered_ja)
    ja_chat_lines: list[str] = []
    ja_by_src: dict[str, list[dict]] = defaultdict(list)

    for ln in ja_prose_lines:
        ja_by_src["fw2_edu_ja"].append({"text": ln, "source": "fw2_edu_ja"})

    for fn, limit in (
        ("natural_topic_chat_train.jsonl", 4000),
        ("natural_everyday_train.jsonl", 4000),
    ):
        p = data_dir / fn
        if not p.exists():
            continue
        src_k = fn.replace("_train.jsonl", "")
        with p.open(encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                txt = str(r.get("text", "")).strip()
                if not _is_clean_text(txt):
                    filtered_ja[0] += 1
                    continue
                row = dict(r)
                row.setdefault("source", src_k)
                ja_by_src[src_k].append(row)
                ja_chat_lines.append(txt)
                if len(ja_by_src[src_k]) >= limit:
                    break

    corpus_caps = {
        "jmultiwoz": 10000,
        "real_persona_chat": 8000,
        "nucc": 8000,
        "jawiki": 8000,
        "childes": 6000,
    }
    jmultiwoz_all: list[dict] = []
    corpus_p = data_dir / "corpus.jsonl"
    if corpus_p.exists():
        wanted_tags = tuple(f'"{s}"' for s in corpus_caps)
        with corpus_p.open(encoding="utf-8") as fh:
            for ln in fh:
                if (
                    len(jmultiwoz_all) >= corpus_caps["jmultiwoz"]
                    and all(len(ja_by_src[s]) >= cap for s, cap in corpus_caps.items() if s != "jmultiwoz")
                ):
                    break
                if not any(tag in ln for tag in wanted_tags):
                    continue
                r = json.loads(ln)
                src = str(r.get("source", ""))
                cap = corpus_caps.get(src)
                if cap is None:
                    continue
                if src == "jmultiwoz":
                    if len(jmultiwoz_all) >= cap:
                        continue
                elif len(ja_by_src[src]) >= cap:
                    continue
                txt = str(r.get("text", "")).strip()
                if not _is_clean_text(txt):
                    filtered_ja[0] += 1
                    continue
                if src == "jmultiwoz":
                    jmultiwoz_all.append(r)
                else:
                    ja_by_src[src].append(r)
                    if src == "jawiki":
                        ja_prose_lines.append(txt)
                    else:
                        ja_chat_lines.append(txt)

    ja_order = ["natural_topic_chat", "real_persona_chat", "nucc", "fw2_edu_ja", "jawiki", "natural_everyday", "childes"]
    ja_rows = _interleave_grouped_rows([ja_by_src[s] for s in ja_order if ja_by_src[s]], block_size=150)

    # --- 2. Balanced Natural English corpora (SODA chat interleaved with FineWeb-Edu EN prose) ---
    en_prose_lines = _load_bin_lines(open_dir / "fw_edu_en_val.bin", tok, count=450000, max_lines=6000, filter_counter=filtered_en)
    en_chat_rows: list[dict] = []
    en_chat_lines: list[str] = []
    soda_p = data_dir / "soda_en_chat_train.jsonl"
    if not soda_p.exists():
        raise FileNotFoundError(f"Missing {soda_p}")
    with soda_p.open(encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            txt = str(r.get("text", "")).strip()
            if not _is_clean_text(txt):
                filtered_en[0] += 1
                continue
            en_chat_rows.append(r)
            en_chat_lines.append(txt)

    en_prose_rows = [{"text": ln, "source": "fw_edu_en"} for ln in en_prose_lines]
    en_rows = _interleave_grouped_rows([en_chat_rows, en_prose_rows], block_size=240)

    # Strict post-filter zero-leakage assertion across all rows & auxiliary lines
    leak_hits = 0
    for txt in (
        [str(r.get("text", "")) for r in ja_rows]
        + [str(r.get("text", "")) for r in jmultiwoz_all]
        + [str(r.get("text", "")) for r in en_rows]
        + ja_prose_lines
        + ja_chat_lines
        + en_prose_lines
        + en_chat_lines
    ):
        if not _is_clean_text(txt):
            leak_hits += 1
    assert leak_hits == 0, f"Detected {leak_hits} forbidden domain rows after filtering!"
    print(
        f"[Stage2A-Audit] filtered_out_ja={filtered_ja[0]:,}, filtered_out_en={filtered_en[0]:,}, "
        f"ja_rows={len(ja_rows):,} ({ {s: len(ja_by_src[s]) for s in ja_order if ja_by_src[s]} }), "
        f"jmultiwoz_polite={len(jmultiwoz_all):,}, en_rows={len(en_rows):,} (soda={len(en_chat_rows):,}, fw_edu={len(en_prose_rows):,}), leak_hits={leak_hits}",
        flush=True,
    )

    # --- 3. Unsupervised language statistics fit & role refinement ---
    ls_ja = UnsupervisedLanguageStats.fit(ja_rows, tree=tree, tokenizer=tok, max_docs=10000, max_lines=70000)
    jmultiwoz_docs_map: defaultdict[str, list[str]] = defaultdict(list)
    for idx_j, r in enumerate(jmultiwoz_all):
        did = r.get("doc_id")
        key = str(did) if did is not None else f"row_{idx_j}"
        jmultiwoz_docs_map[key].append(str(r.get("text", "")).strip())
    ja_polite_docs = list(jmultiwoz_docs_map.values())
    ls_ja.discover_discourse_and_polite_neg([str(r.get("text", "")) for r in ja_rows[:16000]], ja_polite_docs, tokenizer=tok)

    ja_by_doc: defaultdict[str, list[str]] = defaultdict(list)
    for r in ja_rows:
        if r.get("doc_id") is not None:
            ja_by_doc[f"{r.get('source', '')}:{r.get('doc_id')}"].append(str(r.get("text", "")).strip())
    ls_ja.prune_spurious_wh_units(ja_by_doc.values(), tokenizer=tok)
    ls_ja.discover_clause_links_and_anaphora(
        [str(r.get("text", "")) for r in ja_rows[:24000]],
        tokenizer=tok,
        prose_lines=ja_prose_lines,
        chat_lines=ja_chat_lines,
    )

    ls_en = UnsupervisedLanguageStats.fit(en_rows, tree=None, tokenizer=tok, max_docs=10000, max_lines=70000)
    en_by_doc: defaultdict[str, list[str]] = defaultdict(list)
    for r in en_rows:
        if r.get("doc_id") is not None:
            en_by_doc[f"{r.get('source', '')}:{r.get('doc_id')}"].append(str(r.get("text", "")).strip())
    ls_en.prune_spurious_wh_units(en_by_doc.values(), tokenizer=tok)
    ls_en.discover_clause_links_and_anaphora(
        [str(r.get("text", "")) for r in en_rows[:24000]],
        tokenizer=tok,
        prose_lines=en_prose_lines,
        chat_lines=en_chat_lines,
    )

    ls_merged = UnsupervisedLanguageStats.merge([ls_ja, ls_en])

    print("\n=== Stage 2A UnsupervisedLanguageStats Audit ===")
    for name, st in (("JA", ls_ja), ("EN", ls_en), ("MERGED", ls_merged)):
        print(f"[{name}] topic_connectors : {st.topic_connectors}")
        print(f"[{name}] rel_connectors   : {st.rel_connectors[:14]}")
        print(f"[{name}] neg_units        : {st.neg_units}")
        print(f"[{name}] copula_end[:15]  : {st.copula_endings[:15]}")
        print(f"[{name}] question_endings : {st.question_endings}")
        print(f"[{name}] wh_units[:18]    : {st.wh_units[:18]}")
        print(f"[{name}] inflections[:20] : {st.inflection_suffixes[:20]}")
        print(f"[{name}] clause_conj[:12] : {st.clause_conjunctions[:12]}")
        print(f"[{name}] anaph_pron[:12]  : {st.anaphoric_pronouns[:12]}")

    # Strict unsupervised sanity assertions (Principle 7 + zero false-positive content words)
    assert "は" in ls_merged.topic_connectors, f"'は' missing from topic_connectors: {ls_merged.topic_connectors}"
    assert "です" in ls_ja.copula_endings, f"'です' missing from ls_ja.copula_endings: {ls_ja.copula_endings}"
    assert "か" in ls_ja.question_endings, f"'か' missing from ls_ja.question_endings: {ls_ja.question_endings}"
    assert "か" not in ls_ja.copula_endings, f"'か' remained in ls_ja.copula_endings: {ls_ja.copula_endings}"
    assert "の" not in ls_merged.topic_connectors and "には" not in ls_merged.topic_connectors, (
        f"Genitive/compound oblique leaked into topic_connectors: {ls_merged.topic_connectors}"
    )
    assert "ません" in ls_merged.neg_units and "ない" in ls_merged.neg_units, (
        f"JA generic negators missing from neg_units: {ls_merged.neg_units}"
    )
    for bad_ja in ("ている", "てしま", "たの", "たら", "だ", "や"):
        assert bad_ja not in ls_ja.neg_units, f"Non-negation unit {bad_ja!r} leaked into JA neg_units: {ls_ja.neg_units}"
    for bad_en_let in ("a", "d", "e", "l", "n", "o", "r", "s", "t", "w", "y"):
        assert bad_en_let not in ls_en.inflection_suffixes, (
            f"Single letter {bad_en_let!r} leaked into EN inflection_suffixes: {ls_en.inflection_suffixes}"
        )
    assert "not" in ls_merged.neg_units, f"'not' missing from neg_units: {ls_merged.neg_units}"
    fused_hits = [w for w in ("dont", "cant", "isnt", "doesnt", "didnt", "wasnt", "havent", "arent", "wouldnt", "couldnt") if w in ls_merged.neg_units]
    assert len(fused_hits) >= 5, f"Too few fused EN negators discovered ({fused_hits}): {ls_merged.neg_units}"
    assert any(w in ls_ja.wh_units for w in ("何", "なに", "どこ", "いつ", "誰", "だれ", "なぜ", "どう")), (
        f"Real JA WH words missing from ls_ja.wh_units: {ls_ja.wh_units}"
    )
    assert "isnt" not in ls_merged.wh_units and "arent" not in ls_merged.wh_units, (
        f"Negative tag opener leaked into wh_units: {ls_merged.wh_units}"
    )
    for bad in ("yes", "been", "happy", "doing", "want", "having"):
        assert bad not in ls_merged.neg_units, f"False positive {bad!r} in neg_units: {ls_merged.neg_units}"

    out_stats = ROOT / args.out_stats
    ls_merged.save(out_stats)
    audit_path = out_stats.with_name(f"{out_stats.stem}_audit.json")
    audit_payload = {
        "filtered_out_ja": filtered_ja[0],
        "filtered_out_en": filtered_en[0],
        "ja_rows": len(ja_rows),
        "jmultiwoz_polite_rows": len(jmultiwoz_all),
        "en_rows": len(en_rows),
        "ja_source_counts": {s: len(ja_by_src[s]) for s in ja_order if ja_by_src[s]},
        "en_source_counts": {"soda_en_chat": len(en_chat_rows), "fw_edu_en": len(en_prose_rows)},
        "leak_hits": leak_hits,
        "forbidden_term_count": len(ACTIVE_FORBIDDEN_TERMS),
        "unified_agent_isascii": (ROOT / "models" / "unified_agent.py").read_text(encoding="utf-8").count("isascii()"),
        "protomind_core_isascii": (ROOT / "models" / "protomind_core.py").read_text(encoding="utf-8").count("isascii()"),
        "fused_en_negators": fused_hits,
    }
    audit_path.write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {out_stats} and {audit_path}", flush=True)

    out_agent = ROOT / args.out_agent_dir
    out_agent.mkdir(parents=True, exist_ok=True)
    for item in base_dir.iterdir():
        dst = out_agent / item.name
        if item.name == "lang_stats.json":
            continue
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    ls_merged.save(out_agent / "lang_stats.json")
    print(f"Staged checkpoint {out_agent} with natural lang_stats.json ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
