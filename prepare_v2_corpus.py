"""Build unified v2 developmental + adult conversation + encyclopedia corpus (`data_jpn_v2/`).

Uses a strictly language-neutral JSONL record schema:
  {"stage", "source", "doc_id", "turn", "kind": "dialogue"|"reading", "speaker", "train_loss", "text"}

Sources integrated (JPN_LLM is strictly read-only, heldout splits stay isolated):
1. `data_jpn_llm_g3/{corpus.jsonl, heldout.jsonl}`: childes (Rule 17 loss mask), synth_dialogue,
   tinystories, school_g1..g3, aozora_g1..g3, nucc, epistemic_synth, grounded_epistemic.
2. `RealPersonaChat/real-persona-chat-1.0.0.zip`: all 13,583 natural 1-on-1 everyday dialogues.
3. `JMultiWOZ/JMultiWOZ_1.0.zip`: all 4,246 practical task-oriented dialogues.
4. Additional `TinyStories-JA` & `aozorabunko-clean` beyond `data_jpn_llm_g3` (non-overlapping docs).
5. `G:/マイドライブ/jawiki-latest-pages-articles.xml.bz2`: streaming Japanese Wikipedia prose extraction.
6. `data_jpn_v2/natural_epistemic_{train,heldout}.jsonl`: diverse everyday epistemic dialogues.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = Path(r"F:\GLM_PROJECT\JPN_LLM\学習データ")
G3_DIR = ROOT / "data_jpn_llm_g3"
OUT = ROOT / "data_jpn_v2"
WIKI_PATH = Path(r"G:\マイドライブ\jawiki-latest-pages-articles.xml.bz2")

AOZORA_DIVIDER = re.compile(r"^[＊×※・―─\-　\s０-９0-9.=＝*]+$")
RE_REF = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^/]*/>", flags=re.S | re.I)
RE_COMMENT = re.compile(r"<!--.*?-->", flags=re.S)
RE_HTML = re.compile(r"<[^>]+>")
RE_TABLE = re.compile(r"\{\|.*?\|\}", flags=re.S)
RE_LINK_PREFIX = re.compile(r"\[\[(?:File|Image|Category|ファイル|画像|カテゴリ):.*?\]\]", flags=re.I)
RE_WIKI_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
RE_EXT_LINK = re.compile(r"\[https?://[^\s\]]+(?:\s+([^\]]+))?\]")
RE_HEADING = re.compile(r"^=+.*?=+$", flags=re.M)
RE_SPACES = re.compile(r"[ \t\u3000]+")
JP_CHAR = re.compile(r"[ぁ-んァ-ヶ一-龯]")


def _is_heldout(doc_id: str, mod: int = 20) -> bool:
    h = int.from_bytes(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest(), "big")
    return (h % mod) == 0


def clean_wiki_text(raw: str) -> list[str]:
    """Strip MediaWiki markup cleanly into factual prose paragraphs."""
    if not raw or raw.lstrip().startswith(("#REDIRECT", "#redirect", "#転送")):
        return []
    s = RE_COMMENT.sub(" ", raw)
    s = RE_REF.sub(" ", s)
    s = RE_TABLE.sub(" ", s)
    # Iteratively drop nested templates {{...}} without regex recursion
    for _ in range(4):
        prev = s
        s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
        if s == prev:
            break
    s = RE_LINK_PREFIX.sub(" ", s)
    s = RE_WIKI_LINK.sub(r"\1", s)
    s = RE_EXT_LINK.sub(lambda m: m.group(1) or "", s)
    s = RE_HTML.sub(" ", s)
    s = RE_HEADING.sub("\n", s)
    s = s.replace("'''", "").replace("''", "")
    paras: list[str] = []
    for line in s.splitlines():
        ln = RE_SPACES.sub(" ", line.lstrip("*#:; ")).strip()
        if len(ln) < 35 or len(ln) > 700:
            continue
        if any(tok in ln for tok in ("{{", "}}", "[[", "]]", "|", "http://", "https://")):
            continue
        if not JP_CHAR.search(ln):
            continue
        # Stop at standard reference/appendix sections
        if ln in ("脚注", "参考文献", "関連項目", "外部リンク"):
            break
        paras.append(ln)
    return paras[:12]


def _neutralize_g3_row(r: dict) -> dict:
    src = str(r.get("source", ""))
    role = str(r.get("role", "本文"))
    is_reading = (role == "本文")
    train_loss = not (src == "childes" and role in ("子ども", "ほかの子ども"))
    sp = "text" if is_reading else str(r.get("speaker") or role)
    out = {
        "stage": str(r.get("stage", "adult")),
        "source": src,
        "doc_id": str(r.get("doc") or r.get("doc_id") or "0"),
        "turn": int(r.get("turn", 0)),
        "kind": "reading" if is_reading else "dialogue",
        "speaker": sp,
        "train_loss": bool(train_loss),
        "text": str(r.get("text", "")).strip(),
    }
    if r.get("theme"):
        out["theme"] = str(r["theme"])
    return out


def stream_existing_g3(train_fh, held_fh) -> tuple[set[str], set[str], dict]:
    counts = defaultdict(lambda: [0, 0])
    seen_ts: set[str] = set()
    seen_aozora: set[str] = set()
    for fname, out_fh, split in (
        ("corpus.jsonl", train_fh, "train"),
        ("heldout.jsonl", held_fh, "heldout"),
        ("epistemic_train.jsonl", train_fh, "train"),
        ("epistemic_heldout.jsonl", held_fh, "heldout"),
        ("grounded_epistemic_train.jsonl", train_fh, "train"),
        ("grounded_epistemic_heldout.jsonl", held_fh, "heldout"),
    ):
        p = G3_DIR / fname
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = _neutralize_g3_row(json.loads(line))
                if not rec["text"]:
                    continue
                if rec["source"] == "tinystories":
                    seen_ts.add(rec["doc_id"])
                elif rec["source"].startswith("aozora_"):
                    seen_aozora.add(rec["doc_id"])
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                b = counts[f"{split}:{rec['source']}"]
                b[0] += 1
                b[1] += len(rec["text"])
    return seen_ts, seen_aozora, dict(counts)


def stream_natural_epistemic(train_fh, held_fh, counts: dict) -> None:
    for fname, out_fh, split in (
        ("natural_epistemic_train.jsonl", train_fh, "train"),
        ("natural_epistemic_heldout.jsonl", held_fh, "heldout"),
    ):
        p = OUT / fname
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                b = counts.setdefault(f"{split}:{rec['source']}", [0, 0])
                b[0] += 1
                b[1] += len(rec["text"])


def stream_real_persona_chat(train_fh, held_fh, counts: dict) -> None:
    zp = RAW / "RealPersonaChat" / "real-persona-chat-1.0.0.zip"
    if not zp.exists():
        return
    with zipfile.ZipFile(zp) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".json") and "/dialogues/" in n):
            d = json.loads(z.read(name).decode("utf-8"))
            did = f"rpc:{d.get('dialogue_id', Path(name).stem)}"
            is_h = _is_heldout(did)
            fh, split = (held_fh, "heldout") if is_h else (train_fh, "train")
            sp_map: dict[str, str] = {}
            for t_idx, u in enumerate(d.get("utterances", [])):
                txt = str(u.get("text", "")).strip()
                if not txt:
                    continue
                il = str(u.get("interlocutor_id", t_idx % 2))
                if il not in sp_map:
                    sp_map[il] = str(len(sp_map) % 2)
                rec = {
                    "stage": "adult",
                    "source": "real_persona_chat",
                    "doc_id": did,
                    "turn": t_idx,
                    "kind": "dialogue",
                    "speaker": sp_map[il],
                    "train_loss": True,
                    "text": txt,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                b = counts.setdefault(f"{split}:real_persona_chat", [0, 0])
                b[0] += 1
                b[1] += len(txt)


def stream_jmultiwoz(train_fh, held_fh, counts: dict) -> None:
    zp = RAW / "JMultiWOZ" / "JMultiWOZ_1.0.zip"
    if not zp.exists():
        return
    with zipfile.ZipFile(zp) as z:
        jm = json.loads(z.read("JMultiWOZ_1.0/dialogues.json").decode("utf-8"))
        items = jm.items() if isinstance(jm, dict) else enumerate(jm)
        for key, d in sorted(items, key=lambda x: str(x[0])):
            did = f"jmw:{key}"
            is_h = _is_heldout(did)
            fh, split = (held_fh, "heldout") if is_h else (train_fh, "train")
            turns = d.get("turns", []) if isinstance(d, dict) else []
            for t_idx, tr in enumerate(turns):
                txt = str(tr.get("utterance", tr.get("text", ""))).strip()
                if not txt:
                    continue
                sp = "0" if str(tr.get("speaker", "")).upper() == "USER" else "1"
                rec = {
                    "stage": "adult",
                    "source": "jmultiwoz",
                    "doc_id": did,
                    "turn": t_idx,
                    "kind": "dialogue",
                    "speaker": sp,
                    "train_loss": True,
                    "text": txt,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                b = counts.setdefault(f"{split}:jmultiwoz", [0, 0])
                b[0] += 1
                b[1] += len(txt)


def stream_tinystories_ext(train_fh, held_fh, seen_ts: set[str], counts: dict, max_chars: int = 35_000_000) -> None:
    # Skip TinyStories validation split cleanly; read only train-*.jsonl excluding docs already in g3 corpus/heldout
    val_hashes: set[str] = set()
    val_p = RAW / "TinyStories-JA" / "data" / "validation-00000-of-00001.jsonl"
    if val_p.exists():
        with open(val_p, encoding="utf-8") as f:
            for line in f:
                m = re.search(r'"text_hash"\s*:\s*"([0-9a-f]+)"', line)
                if m:
                    val_hashes.add(f"ts:{m.group(1)}")
    total_chars = 0
    for fp in sorted((RAW / "TinyStories-JA" / "data").glob("train-*.jsonl")):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if total_chars >= max_chars:
                    return
                r = json.loads(line)
                did = f"ts:{r['text_hash']}"
                if did in seen_ts or did in val_hashes:
                    continue
                txt = str(r.get("text_ja", "")).strip()
                if not txt:
                    continue
                is_h = _is_heldout(did)
                fh, split = (held_fh, "heldout") if is_h else (train_fh, "train")
                for t_idx, para in enumerate(txt.splitlines()):
                    p_str = para.strip()
                    if not p_str:
                        continue
                    rec = {
                        "stage": "general_reading",
                        "source": "tinystories_ext",
                        "doc_id": did,
                        "turn": t_idx,
                        "kind": "reading",
                        "speaker": "text",
                        "train_loss": True,
                        "text": p_str,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    b = counts.setdefault(f"{split}:tinystories_ext", [0, 0])
                    b[0] += 1
                    b[1] += len(p_str)
                    total_chars += len(p_str)


def stream_aozora_adult(train_fh, held_fh, seen_aozora: set[str], counts: dict, max_chars: int = 30_000_000) -> None:
    gp = RAW / "aozorabunko-clean" / "aozorabunko-dedupe-clean.jsonl.gz"
    if not gp.exists():
        return
    total_chars = 0
    with gzip.open(gp, "rt", encoding="utf-8") as f:
        for line in f:
            if total_chars >= max_chars:
                break
            row = json.loads(line)
            did = f"aozora:{row['meta']['作品ID']}"
            if did in seen_aozora:
                continue
            is_h = _is_heldout(did)
            fh, split = (held_fh, "heldout") if is_h else (train_fh, "train")
            turn_idx = 0
            for para in str(row.get("text", "")).splitlines():
                ps = para.strip()
                if not ps or AOZORA_DIVIDER.fullmatch(ps):
                    continue
                rec = {
                    "stage": "general_reading",
                    "source": "aozora_adult",
                    "doc_id": did,
                    "turn": turn_idx,
                    "kind": "reading",
                    "speaker": "text",
                    "train_loss": True,
                    "text": ps,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                turn_idx += 1
                b = counts.setdefault(f"{split}:aozora_adult", [0, 0])
                b[0] += 1
                b[1] += len(ps)
                total_chars += len(ps)


def stream_jawiki(train_fh, held_fh, counts: dict, max_chars: int = 60_000_000) -> None:
    if not WIKI_PATH.exists():
        print(f"[warn] jawiki not found at {WIKI_PATH}; skipping")
        return
    total_chars = 0
    articles = 0
    with bz2.open(WIKI_PATH, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "page":
                ns = elem.findtext("{*}ns")
                pid = elem.findtext("{*}id") or "0"
                rev = elem.find("{*}revision")
                raw = rev.findtext("{*}text") if rev is not None else ""
                elem.clear()
                if ns != "0" or not raw:
                    continue
                paras = clean_wiki_text(raw)
                if len(paras) < 2:
                    continue
                did = f"jawiki:{pid}"
                is_h = _is_heldout(did)
                fh, split = (held_fh, "heldout") if is_h else (train_fh, "train")
                for t_idx, p_str in enumerate(paras):
                    rec = {
                        "stage": "general_reading",
                        "source": "jawiki",
                        "doc_id": did,
                        "turn": t_idx,
                        "kind": "reading",
                        "speaker": "text",
                        "train_loss": True,
                        "text": p_str,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    b = counts.setdefault(f"{split}:jawiki", [0, 0])
                    b[0] += 1
                    b[1] += len(p_str)
                    total_chars += len(p_str)
                articles += 1
                if articles % 5000 == 0:
                    print(f"  [jawiki] articles={articles:,} chars={total_chars:,}", flush=True)
                if total_chars >= max_chars:
                    break


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    corpus_p = OUT / "corpus.jsonl"
    held_p = OUT / "heldout.jsonl"

    with open(corpus_p, "w", encoding="utf-8", newline="\n") as tr_fh, \
            open(held_p, "w", encoding="utf-8", newline="\n") as ho_fh:
        print("1/6 Importing existing data_jpn_llm_g3...", flush=True)
        seen_ts, seen_aozora, counts = stream_existing_g3(tr_fh, ho_fh)
        print("2/6 Importing natural_epistemic...", flush=True)
        stream_natural_epistemic(tr_fh, ho_fh, counts)
        print("3/6 Importing RealPersonaChat...", flush=True)
        stream_real_persona_chat(tr_fh, ho_fh, counts)
        print("4/6 Importing JMultiWOZ...", flush=True)
        stream_jmultiwoz(tr_fh, ho_fh, counts)
        print("5/6 Streaming TinyStories-JA + Aozora adult extras...", flush=True)
        stream_tinystories_ext(tr_fh, ho_fh, seen_ts, counts, max_chars=35_000_000)
        stream_aozora_adult(tr_fh, ho_fh, seen_aozora, counts, max_chars=30_000_000)
        print("6/6 Streaming jawiki...", flush=True)
        stream_jawiki(tr_fh, ho_fh, counts, max_chars=60_000_000)

    manifest = {
        "schema": ["stage", "source", "doc_id", "turn", "kind", "speaker", "train_loss", "text"],
        "sec": round(time.time() - t0, 1),
        "counts_lines_chars": dict(sorted(counts.items())),
        "corpus_mb": round(corpus_p.stat().st_size / (1024 * 1024), 2),
        "heldout_mb": round(held_p.stat().st_size / (1024 * 1024), 2),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE prepare_v2_corpus in", manifest["sec"], "sec; corpus_mb=", manifest["corpus_mb"], "heldout_mb=", manifest["heldout_mb"])
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v[0]:,} lines / {v[1]:,} chars")


if __name__ == "__main__":
    main()
