"""Collect, as written text, what JPN_LLM grew on up to the 3rd-grade stage (2026-11-26, user: "せめて JPN_LLM での育成に
使用した段階ぐらいまでは全部使って。具体的に言えば小学3年生段階"; decided with the user: the written original text,
conversations and reading only; first adults' speech only, then (same day, user: "当然子どもの番を穴にします") the
child's turns are kept too, marked by role, as the holes to fill in conversation cloze).

JPN_LLM (F:\\GLM_PROJECT\\JPN_LLM, read only) kept most of its material as sound (katakana mora sequences). Here the same
items are taken again from the original data in JPN_LLM/学習データ, following the ids of JPN_LLM's *train* files, so that
nothing JPN_LLM held out for validation or test comes in. Stages follow JPN_LLM's growth (the line 5.x: Stage 0 -> Stage 1/2
-> 5-6 years -> grade 1 -> grade 2 -> grade 3):

  s1_childes CHILDES parent-child conversation, by child's age          (stage1 train + childes_extra train)
  b56        DeepSeek 5-6-year conversations, TinyStories (the same stories JPN_LLM read)
  g1/g2/g3   DeepSeek school conversations of that grade, Aozora children's books of that band
  adult      NUCC adults' everyday conversation (stage0 train). JPN_LLM had it first (sound heard before birth); for
             ProtoMind, which reads text, it comes after grade 3 (2026-11-26, user's decision).
heldout.jsonl has the same sources from JPN_LLM's validation + test ids: evaluation only, never learned.

Left out on purpose (decided with the user): JPN_LLM's drills (kana / kanji / conversion, ~140k), the skill question sets,
and self_fb (JPN_LLM's own replies rewritten by a caregiver role).
Every line has a role: 大人 (an adult speaking), 子ども (the child ProtoMind stands in for: CHILDES Target_Child, the child of
the DeepSeek conversations), ほかの子ども (siblings and other children in CHILDES), 本文 (reading). What ProtoMind hears as
language to absorb is the adults' speech and the reading; the child's turns are where ProtoMind itself would speak, so they
are the holes of the conversation cloze, not heard input.

Cleaned of researcher markup (2026-11-27, docs/principles.md #9):
- Natural orthography mix, colloquialisms, casual grammar, katakana, and DeepSeek spacing are kept raw.
- Corpus-researcher technical markup that no real user would type (CHAT transcription codes, romaji-only CHAT rows,
  NUCC ＜...＞/（...） researcher stage/overlap notes, pure ornament divider lines) is stripped.
- Removed: CHILDES media time stamps (\x15start_end\x15), and CHILDES researcher word spaces in `text`
  (`text_transcribed` keeps word spaces cleanly for segmentation evaluation).

Run:  python prepare_jpn_llm_corpus.py
Outputs: data_jpn_llm_g3/corpus.jsonl (one utterance / one paragraph per line, in growth order), heldout.jsonl, manifest.json
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JL = Path(r"F:\GLM_PROJECT\JPN_LLM")
RAW = JL / "学習データ"
P = JL / "data" / "processed"
OUT = ROOT / "data_jpn_llm_g3"
ADULT_ROLES = {"Mother", "Father", "Grandmother", "Grandfather", "Investigator", "Teacher", "Adult", "Aunt", "Uncle",
               "Caretaker", "Babysitter", "Environment", "Relative", "Visitor", "Observer", "Nurse", "Doctor"}
BULLET = re.compile("\x15[^\x15]*\x15")
SPACES = re.compile("[ \t\u3000]+")
JP_CHAR = re.compile(r"[ぁ-んァ-ヶ一-龯]")
CHAT_BRACKET = re.compile(r"\[[^\]]*\]")
CHAT_AT = re.compile(r"@[A-Za-z0-9_:]+")
CHAT_AMP = re.compile(r"&[=+\-~]?[A-Za-z0-9_]+")
CHAT_PLUS = re.compile(r"\+(?:[/,.!?<>+^\"]+)")
CHAT_FILLER_TOK = re.compile(r"(?<![A-Za-z0-9_ぁ-んァ-ヶ一-龯])(?:www|xxx|yyy|0)(?![A-Za-z0-9_ぁ-んァ-ヶ一-龯])")
NUCC_TAG = re.compile(r"＜[^＞]*＞|<[^>]*>|（[^）]*）")
AOZORA_DIVIDER = re.compile(r"^[＊×※・―─\-　\s０-９0-9.=＝*]+$")


def clean_childes_text(raw: str) -> str:
    """Strip CHAT researcher markup while preserving Japanese text and researcher word spaces."""
    s = BULLET.sub("", raw)
    s = CHAT_BRACKET.sub(" ", s)
    s = CHAT_AT.sub("", s)
    s = s.replace("‡", " ")
    s = CHAT_AMP.sub(" ", s)
    s = CHAT_PLUS.sub(" ", s)
    s = s.replace("<", " ").replace(">", " ")
    s = CHAT_FILLER_TOK.sub(" ", s)
    s = SPACES.sub(" ", s).strip()
    s = re.sub(r" +([。、．，！？!?.,])", r"\1", s)
    s = re.sub(r"^[,.:;+\-\s]+", "", s).strip()
    if not JP_CHAR.search(s):
        return ""
    return s


def clean_nucc_text(raw: str) -> str:
    """Strip researcher ＜...＞/（...） annotations and pure masking rows while keeping natural adult speech."""
    s = NUCC_TAG.sub(" ", raw)
    s = SPACES.sub(" ", s).strip()
    s = re.sub(r" +([。、．，！？!?.,])", r"\1", s)
    if not re.search(r"[ぁ-んァ-ヶ一-龯A-Za-z0-9]", s):
        return ""
    return s


def clean_aozora_text(raw: str) -> str:
    """Drop ornament-only divider paragraphs while keeping all prose/dialogue paragraphs."""
    s = raw.strip()
    if not s or AOZORA_DIVIDER.fullmatch(s):
        return ""
    return s


def ids_of(path: Path, key: str) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line)[key])
    return out


def conv_ids(paths: list[Path]) -> set[str]:
    return {i for p in paths for i in ids_of(p, "conversation_id")}


def nucc(train: set[str]):
    with zipfile.ZipFile(RAW / "名大会話コーパス" / "nucc.zip") as z:
        for name in sorted(n for n in z.namelist() if n.lower().endswith(".txt")):
            cid = f"nucc:{Path(name).stem}"
            if cid not in train:
                continue
            turns, speaker = [], None
            for raw in z.read(name).decode("utf-8-sig").splitlines():
                if not raw.strip():
                    continue
                norm = unicodedata.normalize("NFKC", raw).strip()
                if norm.startswith("@"):
                    speaker = None
                    continue
                m = re.match(r"^([A-Za-z][A-Za-z0-9_-]{0,15})\s*:\s*", norm)
                if m:
                    speaker = m.group(1).upper()
                    body = re.sub(r"^\s*[A-Za-zＡ-Ｚａ-ｚ][A-Za-z0-9Ａ-Ｚａ-ｚ０-９_-]{0,15}\s*[:：]\s*", "", raw, count=1)
                    turns.append([speaker, body.strip()])
                elif speaker is not None and turns:
                    turns.append([speaker, raw.strip()])
            turn_idx = 0
            for sp, text in turns:
                cleaned = clean_nucc_text(text)
                if cleaned:
                    yield {"doc": cid, "turn": turn_idx, "speaker": sp, "role": "大人", "text": cleaned}
                    turn_idx += 1


def childes(train: set[str]):
    convs = []
    for zp in sorted((RAW / "CHILDES日本語").glob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            for name in sorted(n for n in z.namelist() if n.lower().endswith(".cha")):
                cid = f"childes:{zp.stem}:{Path(name).with_suffix('').as_posix().replace('/', ':')}"
                if cid not in train:
                    continue
                text = z.read(name).decode("utf-8-sig")
                roles, age, turns = {}, None, []
                for line in text.splitlines():
                    if line.startswith("@ID:"):
                        f = line.split("\t", 1)[-1].split("|")
                        if len(f) > 7:
                            roles[f[2]] = f[7]
                            if f[2] == "CHI" and f[3]:
                                m = re.match(r"(\d+);(\d+)(?:\.(\d*))?", f[3])
                                if m:
                                    age = int(m.group(1)) * 12 + int(m.group(2)) + (int(m.group(3)) / 30 if m.group(3) else 0)
                    elif line.startswith("*"):
                        sp, _, body = line[1:].partition(":")
                        turns.append([sp, body.strip()])
                    elif line[:1] in (" ", "\t") and turns and not line.strip().startswith(("%", "@")):
                        turns[-1][1] += " " + line.strip()
                convs.append((age if age is not None else 999, cid, roles, turns))
    convs.sort(key=lambda t: (t[0], t[1]))
    for age, cid, roles, turns in convs:
        turn_idx = 0
        for sp, body in turns:
            r = roles.get(sp, "")
            role = "子ども" if r == "Target_Child" else "大人" if r in ADULT_ROLES else "ほかの子ども"
            cleaned = clean_childes_text(body)
            if cleaned:
                yield {"doc": cid, "turn": turn_idx, "speaker": r or sp, "role": role,
                       "text": SPACES.sub("", cleaned), "text_transcribed": cleaned,
                       "child_age_months": round(age, 1) if age != 999 else None}
                turn_idx += 1


def synth(folder: Path, ids: list[str], prefix: str):
    by_req = {}
    for f in sorted(folder.glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    by_req.setdefault(r["request_id"], r)
    missing = 0
    for i in sorted(set(ids)):
        _, req, k = i.rsplit(":", 2)
        r = by_req.get(req)
        if r is None or int(k) >= len(r.get("dialogues") or []):
            missing += 1
            continue
        for t, turn in enumerate(r["dialogues"][int(k)]["turns"]):
            if str(turn.get("text", "")).strip():
                sp = turn.get("speaker")
                yield {"doc": i, "turn": t, "speaker": sp, "role": "大人" if sp == "adult" else "子ども" if sp == "child" else str(sp),
                       "text": str(turn["text"]).strip(), "topic": r.get("topic"), "style": r.get("style")}
    if missing:
        print(prefix, "見つからない会話", missing)


def paragraphs(doc: str, text: str, *, filter_aozora: bool = False):
    turn_idx = 0
    for para in str(text).split("\n"):
        cleaned = clean_aozora_text(para) if filter_aozora else para.strip()
        if cleaned:
            yield {"doc": doc, "turn": turn_idx, "speaker": "本文", "role": "本文", "text": cleaned}
            turn_idx += 1


def tinystories(doc_ids: set[str]):
    want = {d.split(":", 1)[1] for d in doc_ids}
    found = {}
    for f in sorted((RAW / "TinyStories-JA" / "data").glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                m = re.search(r'"text_hash"\s*:\s*"([0-9a-f]+)"', line)
                if m and m.group(1) in want and m.group(1) not in found:
                    found[m.group(1)] = json.loads(line)["text_ja"]
    for h in sorted(found):
        yield from paragraphs(f"ts:{h}", found[h])
    print("TinyStories", len(found), "/", len(want))


def aozora(bands: dict[str, set[str]]):
    texts = {}
    want = set().union(*bands.values())
    with gzip.open(RAW / "aozorabunko-clean" / "aozorabunko-dedupe-clean.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = f"aozora:{row['meta']['作品ID']}"
            if key in want and key not in texts:
                texts[key] = row["text"]
    out = {}
    for b, docs in bands.items():
        out[b] = [p for d in sorted(docs) if d in texts for p in paragraphs(d, texts[d], filter_aozora=True)]
        print("青空文庫", b, sum(d in texts for d in docs), "/", len(docs))
    return out


def build(split: str) -> list[tuple]:
    """split = "train" (JPN_LLM's train ids) or "heldout" (JPN_LLM's validation + test ids; evaluation only)."""
    v2, g23 = P / "rebuild_a_v2", P / "rebuild_a_g23"
    sfx = ["train"] if split == "train" else ["val"]
    sp0 = ["train"] if split == "train" else ["validation", "test"]
    nucc_ids = conv_ids([P / "stage0" / f"{x}.jsonl" for x in sp0])
    childes_ids = conv_ids([P / "stage1" / f"{x}.jsonl" for x in sp0] + [P / "childes_extra_v1" / f"stage1_{x}.jsonl" for x in sp0])
    ids = lambda f: [i for x in sfx for i in ids_of(f.parent / f"{f.name}_{x}.jsonl", "id")]
    docs = lambda f: {i for x in sfx for i in ids_of(f.parent / f"{f.name}_{x}.jsonl", "doc_id")}
    plan = []
    plan.append(("s1_childes", "childes", "親子の会話（子どもの月齢順。研究者の空白と CHAT 転写記号を外した日本語文）", list(childes(childes_ids))))
    plan.append(("b56", "synth_dialogue", "5〜6歳との会話（DeepSeek が作った）",
                 list(synth(RAW / "synth_dialogue_deepseek", ids(v2 / "b56" / "synth_dialogue"), "b56"))))
    plan.append(("b56", "tinystories", "絵本程度の読み物（JPN_LLM と同じ話）", list(tinystories(docs(v2 / "b56" / "tinystories")))))
    ao = aozora({"g1": docs(v2 / "g1" / "aozora_g1"), "g2": docs(v2 / "g2" / "aozora_g2"), "g3": docs(g23 / "g3a" / "aozora_g3")})
    for b, src in (("g1", v2 / "g1" / "school_g1_synth"), ("g2", v2 / "g2" / "school_g2_synth"), ("g3", g23 / "g3a" / "school_g3_synth")):
        plan.append((b, f"school_{b}", f"小{b[1]}との会話（DeepSeek が作った）", list(synth(RAW / "synth_dialogue_school_deepseek", ids(src), b))))
        plan.append((b, f"aozora_{b}", f"青空文庫の児童書（JPN_LLM が小{b[1]}の帯に分けたもの）", ao[b]))
    plan.append(("adult", "nucc", "大人どうしの会話（研究者タグ除外、2026-11-26 決定で小3の後）", list(nucc(nucc_ids))))
    return plan


def write(plan: list[tuple], name: str) -> dict:
    stats, n = [], 0
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for stage, source, note, rows in plan:
            for r in rows:
                f.write(json.dumps({"i": n, "stage": stage, "source": source, **r}, ensure_ascii=False) + "\n")
                n += 1
            by_role = {}
            for r in rows:
                b = by_role.setdefault(r["role"], [0, 0])
                b[0] += 1
                b[1] += len(r["text"])
            stats.append({"stage": stage, "source": source, "note": note, "lines": len(rows), "docs": len({r["doc"] for r in rows}),
                          "chars": sum(len(r["text"]) for r in rows), "by_role": by_role})
            print(name, stage, source, len(rows), flush=True)
    return {"lines": n, "sha256": hashlib.sha256((OUT / f"{name}.jsonl").read_bytes()).hexdigest(), "parts": stats}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = build("train")
    seen = {r["doc"] for _, _, _, rows in train for r in rows}
    held = [(st, so, no, [r for r in rows if r["doc"] not in seen]) for st, so, no, rows in build("heldout")]
    manifest = {"note": __doc__, "corpus": write(train, "corpus"), "heldout": write(held, "heldout")}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v["lines"] for k, v in manifest.items() if k != "note"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
