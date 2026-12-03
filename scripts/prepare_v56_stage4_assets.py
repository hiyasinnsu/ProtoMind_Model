"""Fast deterministic builder for bilingual `lang_stats_v5_6.json` and `stage4_examples_v5_6.pt`."""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.char_lm import DOC_SEP, TURN_A, TURN_B  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.unified_agent import UnsupervisedLanguageStats  # noqa: E402
from train_stage4_dialogue import _load_grouped_docs, build_stage4_examples  # noqa: E402


def main() -> None:
    t0 = time.time()
    data_dir = ROOT / "data_jpn_v2"
    tok = MinimalSubstitutionTokenizer.load(data_dir / "dynamic_unit_tokenizer_v5_32k.json")
    tree = GrowingUnitTree.load(ROOT / "runs" / "first_step" / "branching_tree_f24_dev_all.json")

    ja_texts: list[str] = []
    by_doc_ja: dict[tuple[str, str], list[str]] = defaultdict(list)
    for fn in (
        "natural_everyday_train.jsonl",
        "natural_topic_chat_train.jsonl",
        "natural_epistemic_train.jsonl",
        "diverse_epistemic_train.jsonl",
        "multiturn_epistemic_train.jsonl",
    ):
        p = data_dir / fn
        if not p.exists():
            continue
        taken = 0
        with p.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if fn == "multiturn_epistemic_train.jsonl" and str(r.get("theme", "")).startswith("en_"):
                    continue
                txt = str(r.get("text", "")).strip()
                if txt:
                    if taken < 2000:
                        ja_texts.append(txt)
                    by_doc_ja[(fn, str(r.get("doc_id", "")))].append(txt)
                    taken += 1
                    if taken >= 12000:
                        break
    bk_p = data_dir / "buckets_v5_32k.pt"
    if bk_p.exists():
        bk_tr = torch.load(bk_p, map_location="cpu", weights_only=False).get("train_buckets", {})
        for src_nm in ("real_persona_chat", "jmultiwoz", "natural_topic_chat"):
            if src_nm not in bk_tr:
                continue
            seq_ids = bk_tr[src_nm][0][:120000].tolist()
            decoded = tok.decode(seq_ids)
            taken_src = 0
            for d_idx, doc_chunk in enumerate(decoded.split(DOC_SEP)[:600]):
                turns_d = [
                    ln_d.replace(TURN_A, "").replace(TURN_B, "").strip()
                    for ln_d in doc_chunk.splitlines()
                    if ln_d.strip()
                ]
                if turns_d:
                    by_doc_ja[(f"bk_{src_nm}", f"{d_idx}")].extend(turns_d)
                    for td in turns_d:
                        if taken_src < 2000:
                            ja_texts.append(td)
                            taken_src += 1
    corpus_p = data_dir / "corpus.jsonl"
    if corpus_p.exists():
        seen_c = 0
        with corpus_p.open(encoding="utf-8") as f:
            for ln in f:
                seen_c += 1
                if seen_c > 120000:
                    break
                if not ln.strip():
                    continue
                r = json.loads(ln)
                src = str(r.get("source", ""))
                txt = str(r.get("text", "")).strip()
                if txt and src not in ("epistemic_synth", "synth_dialogue", "grounded_epistemic") and r.get("doc_id"):
                    by_doc_ja[(src, str(r.get("doc_id")))].append(txt)

    ls_ja = UnsupervisedLanguageStats.load(data_dir / "lang_stats_v5_32k.json")
    if ja_texts:
        print(f"[v5.6-assets] Partitioning JA connector roles on {len(ja_texts):,} lines & pruning spurious Wh on {len(by_doc_ja):,} dialogues...", flush=True)
        ls_ja.topic_connectors, ls_ja.rel_connectors = ls_ja.derive_connector_roles(ja_texts, tokenizer=tok)
    ls_ja.prune_spurious_wh_units(by_doc_ja.values(), tokenizer=tok)
    ls_ja.discover_discourse_and_polite_neg(ja_texts, by_doc_ja.values(), tokenizer=tok)
    print(f"  JA topic_connectors: {ls_ja.topic_connectors}", flush=True)
    print(f"  JA rel_connectors:   {ls_ja.rel_connectors}", flush=True)
    print(f"  JA neg_units:        {ls_ja.neg_units}", flush=True)
    print(f"  JA wh_units:         {ls_ja.wh_units}", flush=True)
    print(f"  JA question_endings: {ls_ja.question_endings}", flush=True)
    print(f"  JA discourse_openers:{ls_ja.discourse_openers[:15]}", flush=True)
    assert "は" in ls_ja.topic_connectors and "も" not in ls_ja.topic_connectors, (
        f"Unexpected JA topic_connectors: {ls_ja.topic_connectors}"
    )
    assert "を" not in ls_ja.topic_connectors and "の" not in ls_ja.topic_connectors
    assert "は" not in ls_ja.question_endings, f"Topic connector leaked into question_endings: {ls_ja.question_endings}"
    assert "ない" in ls_ja.neg_units and any("ませ" in u for u in ls_ja.neg_units), (
        f"Missing expected JA neg_units in {ls_ja.neg_units}"
    )
    assert "かもしれません" not in ls_ja.neg_units
    assert len(ls_ja.discourse_openers) > 0
    assert "いくつ" in ls_ja.wh_units and "どこ" in ls_ja.wh_units and "何" in ls_ja.wh_units, (
        f"Missing core JA Wh words in {ls_ja.wh_units}"
    )

    en_rows: list[dict] = []
    for fn in ("multiturn_epistemic_train.jsonl", "soda_en_chat_train.jsonl"):
        p = data_dir / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        with p.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("source") == "soda_en_chat" or str(r.get("theme", "")).startswith("en_"):
                    en_rows.append(r)

    print(f"[v5.6-assets] Fitting English UnsupervisedLanguageStats on {len(en_rows):,} rows...", flush=True)
    ls_en = UnsupervisedLanguageStats.fit(en_rows, tree=None, tokenizer=tok)
    print(f"  EN topic_connectors: {ls_en.topic_connectors}", flush=True)
    print(f"  EN rel_connectors:   {ls_en.rel_connectors}", flush=True)
    print(f"  EN neg_units:        {ls_en.neg_units}", flush=True)
    print(f"  EN leading_det:      {ls_en.leading_determiners}", flush=True)
    print(f"  EN wh_units[:10]:    {ls_en.wh_units[:10]}", flush=True)
    print(f"  EN discourse_openers:{ls_en.discourse_openers[:15]}", flush=True)

    assert "is" in ls_en.topic_connectors and "are" in ls_en.topic_connectors, f"Missing is/are in {ls_en.topic_connectors}"
    assert "to" in ls_en.rel_connectors and "to" not in ls_en.topic_connectors, (
        f"Expected 'to' in EN rel_connectors and not topic_connectors, got topic={ls_en.topic_connectors}, rel={ls_en.rel_connectors}"
    )
    assert "not" in ls_en.neg_units, f"Missing not in {ls_en.neg_units}"
    assert "been" not in ls_en.neg_units and "yes" not in ls_en.neg_units, f"Spurious EN neg_units: {ls_en.neg_units}"
    assert "what" in ls_en.wh_units, f"Missing what in {ls_en.wh_units}"
    assert len(ls_en.discourse_openers) > 0

    ls_v56 = UnsupervisedLanguageStats.merge([ls_ja, ls_en])
    ls_out = data_dir / "lang_stats_v5_6.json"
    ls_v56.save(ls_out)
    print(f"[v5.6-assets] Saved bilingual {ls_out} ({time.time() - t0:.1f}s)", flush=True)

    base_cache_p = data_dir / "stage4_examples_v5_32k.pt"
    base_cache = torch.load(base_cache_p, map_location="cpu", weights_only=False)
    train_ex: dict[str, list[dict]] = {k: list(v) for k, v in base_cache["train_ex"].items()}
    val_ex: dict[str, list[dict]] = {k: list(v) for k, v in base_cache["val_ex"].items()}

    rebuild_files = [
        ("multiturn_epistemic_train.jsonl", "multiturn_epistemic_heldout.jsonl", "multiturn_epistemic"),
        ("soda_en_chat_train.jsonl", "soda_en_chat_heldout.jsonl", "soda_en_chat"),
        ("diverse_epistemic_train.jsonl", "diverse_epistemic_heldout.jsonl", "diverse_epistemic"),
        ("natural_epistemic_train.jsonl", "natural_epistemic_heldout.jsonl", "natural_epistemic"),
    ]
    tr_docs: dict[str, list[list[dict]]] = {}
    va_docs: dict[str, list[list[dict]]] = {}
    for tr_fn, va_fn, sname in rebuild_files:
        tr_p = data_dir / tr_fn
        va_p = data_dir / va_fn
        if tr_p.exists():
            tr_docs.update(_load_grouped_docs(tr_p, {sname}, 0, 20261130))
        if va_p.exists():
            va_docs.update(_load_grouped_docs(va_p, {sname}, 250, 20261131))

    new_tr = build_stage4_examples(tr_docs, tok, tree, ls_v56, 512)
    new_va = build_stage4_examples(va_docs, tok, tree, ls_v56, 512)
    train_ex.update(new_tr)
    val_ex.update(new_va)

    mt_all = train_ex.get("multiturn_epistemic", [])
    mt_active = sum(1 for x in mt_all if int(x.get("desk_sig", 0)) != 0)
    assert mt_active > 0, "Expected active WorkingDesk examples in multiturn_epistemic!"

    # Also verify English multiturn_epistemic specifically produces active desk_sig != 0
    en_only_docs = {"mt_en": [d for d in tr_docs.get("multiturn_epistemic", []) if str(d[0].get("theme", "")).startswith("en_")]}
    en_chk = build_stage4_examples(en_only_docs, tok, tree, ls_v56, 512).get("mt_en", [])
    en_active = sum(1 for x in en_chk if int(x.get("desk_sig", 0)) != 0)
    print(f"[v5.6-assets] multiturn_epistemic: total={len(mt_all)} active={mt_active} | EN subset total={len(en_chk)} active={en_active}", flush=True)
    assert en_active > 0, f"English multiturn_epistemic had 0 desk_active examples!"

    out_cache = data_dir / "stage4_examples_v5_6.pt"
    torch.save({"train_ex": train_ex, "val_ex": val_ex}, out_cache)
    print("Train examples:", {k: len(v) for k, v in sorted(train_ex.items())}, flush=True)
    print("Val examples:", {k: len(v) for k, v in sorted(val_ex.items())}, flush=True)

    tmp_prep = ROOT / "_tmp_prep_s4"
    if tmp_prep.exists():
        shutil.rmtree(tmp_prep, ignore_errors=True)
    print(f"DONE v5.6 assets in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
