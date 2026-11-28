"""Multi-Stage Real Dialogue Training for `ProtoMind-Baby` (`train_baby_dialogue.py`).

Stage 1 (Read-Only JPN_LLM Infant Dialogue Corpora — Caregiver Speech ONLY):
  - `JPN_LLM/学習データ/synth_dialogue_deepseek/pilot_v1.jsonl` (1,000 adult caregiver train + 100 held-out eval)
  - `JPN_LLM/学習データ/CHILDES日本語/Hamasaki.zip` (400 cleaned *MOT: mother utterances; *CHI: babbling excluded)
  - All spaces stripped before passing into `BabyMind.hear()` (strictly zero pre-segmentation).

Stage 2 (160-Turn Multi-Topic Live Caregiver Dialogue via OpenCode `deepseek-v4.1-flash` ONLY):
  - Strictly follows Phase 12 Governance (`ALLOWED_OPENCODE_MODELS = {"deepseek-v4.1-flash"}`,
    `MAX_CAREGIVER_COST_USD = 0.20`, RPM pacer >= 0.75s, distinct error counters).
  - 8 contrasting objects x 20 interleaved rounds grounded via 12 anonymous `ev_00..ev_11` events.
  - Compares `Stage 1 + Stage 2` vs `Zero-Pretraining (Stage 2 only)` replay on identical turns.

Stage 3 (Save, Reload Verify, Meaning/Fragment Audit, Interactive Probe & Reports):
  - Saves `runs/p12_baby_dialogue_brain.json` for `chat_baby_mind.py --load ...`
  - Writes `runs/p12_dialogue_training_report.json` & `outputs/phase12_dialogue_training.html`
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.caregiver_env import (
    MAX_CAREGIVER_COST_USD,
    CaregiverTurn,
    CostLimitExceeded,
    OpenCodeCaregiverEnv,
    validate_caregiver_model,
)
from baby_mind.developmental_mind import BabyMind
from baby_mind.segmentation import boundary_prf
from chat_baby_mind import handle_command

JPN_LLM_SYNTH = Path(r"F:\GLM_PROJECT\JPN_LLM\学習データ\synth_dialogue_deepseek\pilot_v1.jsonl")
JPN_LLM_CHILDES_ZIP = Path(r"F:\GLM_PROJECT\JPN_LLM\学習データ\CHILDES日本語\Hamasaki.zip")

BRAIN_OUT = ROOT / "runs" / "p12_baby_dialogue_brain.json"
REPORT_JSON_OUT = ROOT / "runs" / "p12_dialogue_training_report.json"
REPORT_HTML_OUT = ROOT / "outputs" / "phase12_dialogue_training.html"

_STRIP_RE = re.compile(r"[。、！？!?「」『』（）()\s　・〜～.,:;\"'`]+")
_JPN_ONLY_RE = re.compile(r"^[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFFー]+$")
_CHAT_BRACKET_RE = re.compile(r"\[[^\]]*\]|<[^>]*>|&\S+|\(\.+\)")

# External Caregiver World Model ONLY (NEVER passed into BabyMind core)
EVENT_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "ev_00": ("くだものだよ", "くだものじゃないよ"),
    "ev_01": ("あかいよ", "あかくないよ"),
    "ev_02": ("まるいかたちだよ", "まるくないよ"),
    "ev_03": ("あまくておいしいよ", "あまくないよ"),
    "ev_04": ("きいろいよ", "きいろくないよ"),
    "ev_05": ("じぶんでうごくよ", "じぶんでうごかないよ"),
    "ev_06": ("たいややきんぞくののりものだよ", "のりものじゃないよ"),
    "ev_07": ("せんろのうえをはしるよ", "せんろははしらないよ"),
    "ev_08": ("けがふさふさだよ", "けははえていないよ"),
    "ev_09": ("みずのなかをおよぐよ", "みずのなかはおよがないよ"),
    "ev_10": ("かみをちょきちょききるどうぐだよ", "きるどうぐじゃないよ"),
    "ev_11": ("みずをいれるまるいどうぐだよ", "みずはいれられないよ"),
}

OBJECTS_8: dict[str, set[str]] = {
    "りんご": {"ev_00", "ev_01", "ev_02", "ev_03"},
    "ばなな": {"ev_00", "ev_03", "ev_04"},
    "くるま": {"ev_05", "ev_06"},
    "でんしゃ": {"ev_05", "ev_06", "ev_07"},
    "いぬ": {"ev_05", "ev_08"},
    "さかな": {"ev_05", "ev_09"},
    "はさみ": {"ev_10"},
    "こっぷ": {"ev_02", "ev_11"},
}
ALL_EVENTS = tuple(sorted(EVENT_DESCRIPTIONS.keys()))


def _clean_jpn_tokens_and_raw(spaced_text: str) -> tuple[list[str], str] | None:
    parts = [ _STRIP_RE.sub("", t) for t in spaced_text.strip().split() ]
    toks = [p for p in parts if p and _JPN_ONLY_RE.match(p)]
    if not toks:
        return None
    raw = "".join(toks)
    if not (4 <= len(raw) <= 24) or not _JPN_ONLY_RE.match(raw):
        return None
    return toks, raw


def load_synth_dialogue(train_n: int = 1000, eval_n: int = 100, seed: int = 20261125) -> tuple[list[dict], list[dict]]:
    pool: list[dict] = []
    seen_raw: set[str] = set()
    with JPN_LLM_SYNTH.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            for dg in obj.get("dialogues", []):
                for tr in dg.get("turns", []):
                    if tr.get("speaker") != "adult":
                        continue
                    parsed = _clean_jpn_tokens_and_raw(str(tr.get("text", "")))
                    if parsed is None:
                        continue
                    toks, raw = parsed
                    if raw in seen_raw:
                        continue
                    seen_raw.add(raw)
                    pool.append({"raw": raw, "tokens": toks, "speaker_id": "synth_adult", "source": "synth_dialogue"})
    rng = random.Random(seed)
    rng.shuffle(pool)
    train = pool[:train_n]
    heldout = pool[train_n : train_n + eval_n]
    return train, heldout


def load_childes_hamasaki(max_n: int = 400) -> list[dict]:
    import zipfile

    out: list[dict] = []
    with zipfile.ZipFile(JPN_LLM_CHILDES_ZIP) as zf:
        cha_files = sorted(n for n in zf.namelist() if n.endswith(".cha"))
        for fname in cha_files:
            lines = zf.read(fname).decode("utf-8", errors="replace").splitlines()
            for line in lines:
                if not line.startswith("*MOT:"):
                    continue
                body = line.split("\t", 1)[1] if "\t" in line else line[5:]
                body = _CHAT_BRACKET_RE.sub("", body)
                body = re.sub(r"[a-zA-Z0-9_@+<>\-/\\.,:;\"'!?*]+", " ", body)
                raw = _STRIP_RE.sub("", body)
                if not (4 <= len(raw) <= 22):
                    continue
                if not _JPN_ONLY_RE.match(raw):
                    continue
                out.append({"raw": raw, "speaker_id": "childes_mot", "source": "childes_hamasaki"})
                if len(out) >= max_n:
                    return out
    return out


def _call_caregiver_world_turn(
    env: OpenCodeCaregiverEnv,
    *,
    obj_word: str,
    pos_ids: list[str],
    neg_ids: list[str],
    baby_reply: str,
    turn_index: int,
) -> CaregiverTurn:
    validate_caregiver_model(env.model)
    if env.stats.list_cost_usd >= env.max_cost_usd:
        env.stats.aborted_reason = f"cost_cap_reached:{env.stats.list_cost_usd:.4f}>={env.max_cost_usd:.4f}"
        raise CostLimitExceeded(env.stats.aborted_reason)
    if not env.api_key:
        env.stats.api_error += 1
        env.stats.last_error_msg = "Missing OPENCODE_API_KEY"
        return CaregiverTurn(text="", speaker_id="caregiver_live", error_type="api_error", error_msg=env.stats.last_error_msg)

    pos_hints = "、".join(EVENT_DESCRIPTIONS[e][0] for e in pos_ids)
    neg_hints = "、".join(EVENT_DESCRIPTIONS[e][1] for e in neg_ids)
    frames = [
        f"『{obj_word}は〜』の形で自然な短い1文を返してください。",
        f"『{obj_word}って〜』または『{obj_word}が〜』の形で自然な短い1文を返してください。",
        f"『これは{obj_word}だよ、〜』または『みて、{obj_word}は〜』の形で自然な短い1文を返してください。",
        f"『{obj_word}は〜』や『{obj_word}を〜』の形で自然な短い1文を返してください。",
    ]
    frame_hint = frames[turn_index % len(frames)]
    sys_prompt = (
        "あなたは幼児にやさしく語りかける日本語の養育者です。\n"
        "指定された対象のことばを必ず文中にそのまま含め、肯定または否定の性質を1つだけ含む、"
        "短く自然な日本語1文（8〜18文字、ひらがな・カタカナ中心、記号は句点なし・空白なし）で話しかけてください。\n"
        '出力は {"text": "..."} のJSON1行のみ。'
    )
    user_msg = (
        f"turn={turn_index}, 対象={obj_word}, 肯定観察=[{pos_hints}], 否定観察=[{neg_hints}], "
        f"赤ちゃんの直前発話={baby_reply[:30]!r}。"
        f"{frame_hint}"
    )
    payload = json.dumps({
        "model": env.model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 96,
        "temperature": 0.45,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
    }).encode("utf-8")

    backoff = 2.0
    last_err = ""
    for attempt in range(3):
        env._pace()
        req = urllib.request.Request(
            env.endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {env.api_key}",
                "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()),
                "User-Agent": "opencode-cli/1.0",
            },
            method="POST",
        )
        try:
            env.stats.calls += 1
            with urllib.request.urlopen(req, timeout=25) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            env._charge_usage(body.get("usage") or {})
            if env.stats.list_cost_usd > env.max_cost_usd:
                env.stats.aborted_reason = f"cost_cap_exceeded:{env.stats.list_cost_usd:.4f}"
                raise CostLimitExceeded(env.stats.aborted_reason)
            choice = (body.get("choices") or [{}])[0]
            if choice.get("finish_reason") == "length":
                env.stats.length_truncation += 1
                return CaregiverTurn(text="", speaker_id="caregiver_live", error_type="length_truncation")
            content = (choice.get("message") or {}).get("content", "")
            s = content.strip()
            if "{" in s and "}" in s:
                s = s[s.find("{") : s.rfind("}") + 1]
            obj = json.loads(s)
            txt = _STRIP_RE.sub("", str(obj.get("text", "")).strip())
            if not txt:
                env.stats.parse_error += 1
                return CaregiverTurn(text="", speaker_id="caregiver_live", error_type="parse_error")
            return CaregiverTurn(text=txt, speaker_id="caregiver_live", pos_events=pos_ids, neg_events=neg_ids)
        except CostLimitExceeded:
            raise
        except json.JSONDecodeError:
            env.stats.parse_error += 1
            return CaregiverTurn(text="", speaker_id="caregiver_live", error_type="parse_error")
        except urllib.error.HTTPError as exc:
            err_txt = exc.read().decode("utf-8", errors="replace")[:180]
            last_err = f"HTTP {exc.code}: {err_txt}"
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(backoff)
                backoff *= 2.0
                continue
            env.stats.last_error_msg = last_err
            env.stats.api_error += 1
            return CaregiverTurn(text="", speaker_id="caregiver_live", error_type="api_error", error_msg=last_err)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < 2:
                time.sleep(backoff)
                backoff *= 2.0
                continue
            env.stats.last_error_msg = last_err
            env.stats.api_error += 1
            return CaregiverTurn(text="", speaker_id="caregiver_live", error_type="api_error", error_msg=last_err)

    env.stats.last_error_msg = last_err
    env.stats.api_error += 1
    return CaregiverTurn(text="", speaker_id="caregiver_live", error_type="api_error", error_msg=last_err)


def _eval_heldout_seg(mind: BabyMind, heldout: list[dict]) -> dict[str, float]:
    preds = [mind.segmenter.segment(h["raw"]) for h in heldout]
    golds = [h["tokens"] for h in heldout]
    return boundary_prf(preds, golds)


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261125)

    # 1. Load Stage 1 JPN_LLM infant corpora (spaces stripped before feeding BabyMind)
    synth_train, synth_eval = load_synth_dialogue(train_n=1000, eval_n=100, seed=20261125)
    childes_utts = load_childes_hamasaki(max_n=400)

    # Interleave 1,000 synth + 400 CHILDES deterministically
    stage1_stream: list[dict] = []
    si = ci = 0
    for idx in range(len(synth_train) + len(childes_utts)):
        if ci < len(childes_utts) and (idx % 7 in (2, 5) or si >= len(synth_train)):
            stage1_stream.append(childes_utts[ci])
            ci += 1
        else:
            stage1_stream.append(synth_train[si])
            si += 1

    print(
        f"[Stage 1] Loaded JPN_LLM corpora: synth_train={len(synth_train)}, "
        f"childes_hamasaki={len(childes_utts)}, heldout_seg={len(synth_eval)}",
        flush=True,
    )

    mind = BabyMind()
    probe_sentences = ["きょうのばんごはん", "りんごはあかいよ", "くるまがはしるね", "いぬとさんぽする", "おふろにはいるよ"]
    stage1_milestones: list[dict] = []
    s1_ckpt_turns = {0, 50, 200, 600, 1000, len(stage1_stream)}

    def _snap(turn_label: int) -> dict:
        prf = _eval_heldout_seg(mind, synth_eval)
        return {
            "turn": turn_label,
            "stats": mind.stats(),
            "heldout_bunsetsu_seg": prf,
            "probe_segs": {s: mind.segmenter.segment(s) for s in probe_sentences},
        }

    stage1_milestones.append(_snap(0))
    for i, item in enumerate(stage1_stream, start=1):
        mind.hear(item["raw"], speaker_id=item["speaker_id"], refresh_memory=(i % 200 == 0 or i == len(stage1_stream)))
        if i in s1_ckpt_turns:
            if i != len(stage1_stream):
                mind.memory.refresh_classifications()
            snap = _snap(i)
            stage1_milestones.append(snap)
            print(
                f"  [S1 t={i:4d}] words={snap['stats']['words']:3d}, cands={snap['stats']['candidates']:3d}, "
                f"const={snap['stats']['constructions']:3d}, heldout_F1={snap['heldout_bunsetsu_seg']['f1']:.3f}",
                flush=True,
            )

    # 2. Stage 2 Live Caregiver Dialogue (160 turns = 8 objects x 20 contrasting rounds)
    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENCODE_API_KEY is required for Stage 2 live caregiver training.")

    env = OpenCodeCaregiverEnv(model="deepseek-v4.1-flash", api_key=api_key, max_cost_usd=MAX_CAREGIVER_COST_USD)
    obj_names = list(OBJECTS_8.keys())
    schedule: list[tuple[str, list[str], list[str]]] = []
    for rnd in range(20):
        order = list(obj_names)
        rng.shuffle(order)
        for obj_w in order:
            pos_pool = sorted(OBJECTS_8[obj_w])
            neg_pool = [e for e in ALL_EVENTS if e not in OBJECTS_8[obj_w]]
            pos_pick = rng.sample(pos_pool, k=min(2, len(pos_pool))) if len(pos_pool) >= 2 and rng.random() < 0.7 else [rng.choice(pos_pool)]
            neg_pick = rng.sample(neg_pool, k=2)
            schedule.append((obj_w, pos_pick, neg_pick))

    print(f"[Stage 2] Starting 160-turn live multi-topic caregiver dialogue (deepseek-v4.1-flash ONLY)...", flush=True)
    live_log: list[dict] = []
    stage2_milestones: list[dict] = []
    baby_reply = "..."
    aborted_reason: str | None = None

    for step_idx, (obj_w, pos_ids, neg_ids) in enumerate(schedule, start=1):
        try:
            cg = _call_caregiver_world_turn(
                env,
                obj_word=obj_w,
                pos_ids=pos_ids,
                neg_ids=neg_ids,
                baby_reply=baby_reply,
                turn_index=step_idx,
            )
        except CostLimitExceeded as exc:
            aborted_reason = str(exc)
            break

        if cg.error_type is not None or not cg.text:
            live_log.append({
                "live_turn": step_idx,
                "target_object": obj_w,
                "error_type": cg.error_type,
                "error_msg": cg.error_msg,
                "caregiver_text": "",
                "pos_events": pos_ids,
                "neg_events": neg_ids,
            })
            continue

        res = mind.hear(
            cg.text,
            speaker_id=cg.speaker_id,
            pos_events=pos_ids,
            neg_events=neg_ids,
            refresh_memory=(step_idx % 40 == 0 or step_idx == len(schedule)),
        )
        baby_reply = res.utterance
        live_log.append({
            "live_turn": step_idx,
            "target_object": obj_w,
            "error_type": None,
            "caregiver_text": cg.text,
            "pos_events": pos_ids,
            "neg_events": neg_ids,
            "baby_tokens": res.tokens,
            "baby_reply": res.utterance,
            "eig_question": res.eig_question[2] if res.eig_question else None,
            "n_contras": len(res.contradictions),
        })
        if step_idx % 20 == 0:
            mind.memory.refresh_classifications()
            st = mind.stats()
            prf2 = _eval_heldout_seg(mind, synth_eval)
            stage2_milestones.append({
                "live_turn": step_idx,
                "total_turns": mind.turn_count,
                "stats": st,
                "heldout_bunsetsu_seg": prf2,
            })
            print(
                f"  [S2 live={step_idx:3d}] words={st['words']:3d}, const={st['constructions']:3d}, "
                f"concepts={st['concepts']:2d}, blocks={st['blocks']:2d}, cost=${env.stats.list_cost_usd:.5f} | "
                f"ex: {cg.text!r} -> {res.tokens} -> {res.utterance!r}",
                flush=True,
            )

    # 2b. Zero-Pretraining Ablation (replay exact recorded Stage 2 utterances into a blank BabyMind)
    mind_no_pretrain = BabyMind()
    valid_live = [x for x in live_log if x.get("error_type") is None and x.get("caregiver_text")]
    for j, x in enumerate(valid_live, start=1):
        mind_no_pretrain.hear(
            x["caregiver_text"],
            speaker_id="caregiver_live",
            pos_events=x["pos_events"],
            neg_events=x["neg_events"],
            refresh_memory=(j % 40 == 0 or j == len(valid_live)),
        )
    no_pre_stats = mind_no_pretrain.stats()
    no_pre_seg = _eval_heldout_seg(mind_no_pretrain, synth_eval)

    # 3. Save trained brain + verify reload + probe with chat_baby_mind
    BRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    mind.save_brain(BRAIN_OUT)
    reloaded = BabyMind.load_brain(BRAIN_OUT)
    assert reloaded.stats() == mind.stats(), "Brain save/reload state mismatch!"

    cli_snapshots = {}
    for cmd in ["/brain", "/words", "/grammar", "/blocks", "/events"]:
        _, msg, _ = handle_command(reloaded, cmd)
        cli_snapshots[cmd] = msg

    probe_inputs = [
        ("user_mom", "おはよう"),
        ("user_mom", "りんごはあかいよ"),
        ("user_dad", "りんごはあかくないよ"),
        ("user_mom", "くるまははしるよ"),
        ("user_mom", "いぬがはしるね"),
        ("user_mom", "さかなはみずにおよぐよ"),
        ("user_mom", "きょうのばんごはんはカレーだよ"),
        ("user_mom", "はさみはきるものだよ"),
        ("user_mom", "こっぷはまるいね"),
        ("user_mom", "ゾルグはあかくてまるいよ"),
    ]
    probe_results: list[dict] = []
    for spk, txt in probe_inputs:
        r = reloaded.hear(txt, speaker_id=spk)
        probe_results.append({
            "speaker": spk,
            "input": txt,
            "tokens": r.tokens,
            "construction_id": r.parse.construction_id,
            "core_tokens": list(r.parse.core_tokens),
            "reply": r.utterance,
            "contradictions": len(r.contradictions),
        })

    # Inspect concept clusters on final Stage 1+2 brain (only if >= 6 concepts present)
    n_c = len(mind.lattice.concept_order)
    clusters_learned = mind.lattice.cluster_concepts(n_clusters=min(4, max(1, n_c))) if n_c >= 2 else {}
    blocks_dump = {str(bid): sorted(elems) for bid, elems in sorted(mind.lattice.blocks.items())}
    top_words = sorted(
        ((w, mind.segmenter.substrs[w].count) for w in mind.segmenter.words if w in mind.segmenter.substrs),
        key=lambda kv: -kv[1],
    )[:40]
    top_constructions = [
        {"cid": c.cid, "support": c.support_count, "pattern": " ".join(c.pattern)}
        for c in sorted(mind.grammar.constructions.values(), key=lambda x: -x.support_count)[:15]
    ]

    strict_frags = ["りん", "んご", "るま", "ばな", "なな", "でん", "んしゃ", "さか", "はさ", "さみ", "こっ", "っぷ"]
    homograph_words = ["くる", "かな"]
    meaning_fragment_check = {
        "strict_fragments_in_words": [f for f in strict_frags if f in mind.segmenter.words],
        "homograph_words_in_words": [h for h in homograph_words if h in mind.segmenter.words],
        "fragments_in_words": [f for f in strict_frags + homograph_words if f in mind.segmenter.words],
        "single_char_word_ratio": sum(1 for w in mind.segmenter.words if len(w) == 1) / max(1, len(mind.segmenter.words)),
        "single_char_words": sorted(w for w in mind.segmenter.words if len(w) == 1),
        "target_objects_in_words": [w for w in OBJECTS_8 if w in mind.segmenter.words],
        "target_objects_in_lexicon": [w for w in OBJECTS_8 if w in mind.lexicon.surface_to_concepts],
    }

    report = {
        "wall_sec": time.time() - t0,
        "brain_path": str(BRAIN_OUT),
        "stage1_corpora": {
            "synth_train_turns": len(synth_train),
            "childes_hamasaki_turns": len(childes_utts),
            "total_stage1_turns": len(stage1_stream),
            "heldout_eval_turns": len(synth_eval),
            "note": "Caregiver speech only (*MOT: and synth adult); spaces stripped completely before BabyMind.hear(); pilot_v1.jsonl spacing is bunsetsu-style.",
            "milestones": stage1_milestones,
        },
        "stage2_live_caregiver": {
            "model": "deepseek-v4.1-flash",
            "max_cost_cap_usd": MAX_CAREGIVER_COST_USD,
            "planned_turns": len(schedule),
            "successful_turns": len(valid_live),
            "aborted_reason": aborted_reason or env.stats.aborted_reason,
            "usage": {
                "calls": env.stats.calls,
                "prompt_tokens": env.stats.prompt_tokens,
                "completion_tokens": env.stats.completion_tokens,
                "list_cost_usd": env.stats.list_cost_usd,
                "api_error": env.stats.api_error,
                "parse_error": env.stats.parse_error,
                "length_truncation": env.stats.length_truncation,
                "last_error_msg": env.stats.last_error_msg,
            },
            "milestones": stage2_milestones,
            "sample_turns_head": live_log[:12],
            "sample_turns_tail": live_log[-12:],
        },
        "ablation_no_pretraining_stage2_only": {
            "stats": no_pre_stats,
            "heldout_bunsetsu_seg": no_pre_seg,
            "sample_probe_segs": {s: mind_no_pretrain.segmenter.segment(s) for s in probe_sentences},
        },
        "final_brain_stage1_plus_2": {
            "stats": mind.stats(),
            "meaning_fragment_check": meaning_fragment_check,
            "heldout_bunsetsu_seg": _eval_heldout_seg(mind, synth_eval),
            "top_words_40": top_words,
            "top_constructions_15": top_constructions,
            "blocks": blocks_dump,
            "concept_clusters": clusters_learned,
            "cli_snapshots": cli_snapshots,
        },
        "interactive_probe_on_reloaded": probe_results,
    }
    REPORT_JSON_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Simple readable HTML summary
    s1_rows = "\n".join(
        f"<tr><td>t={m['turn']}</td><td>{m['stats']['words']}</td><td>{m['stats']['constructions']}</td>"
        f"<td>{m['heldout_bunsetsu_seg']['f1']:.3f} (P={m['heldout_bunsetsu_seg']['precision']:.3f}, R={m['heldout_bunsetsu_seg']['recall']:.3f})</td></tr>"
        for m in stage1_milestones
    )
    s2_rows = "\n".join(
        f"<tr><td>live={m['live_turn']} (総t={m['total_turns']})</td><td>{m['stats']['words']}</td>"
        f"<td>{m['stats']['constructions']}</td><td>{m['stats']['concepts']}</td><td>{m['stats']['blocks']}</td>"
        f"<td>{m['heldout_bunsetsu_seg']['f1']:.3f}</td></tr>"
        for m in stage2_milestones
    )
    probe_rows = "\n".join(
        f"<tr><td>{html.escape(p['speaker'])}</td><td>{html.escape(p['input'])}</td>"
        f"<td>{html.escape(' / '.join(p['tokens']))}</td><td>{html.escape(p['reply'])}</td></tr>"
        for p in probe_results
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>ProtoMind-Baby 実対話学習レポート</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1a1a1a}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}
th,td{{border:1px solid #d0d7de;padding:6px 10px;text-align:left;font-size:13px}}
th{{background:#f6f8fa}}
pre{{background:#f6f8fa;padding:12px;overflow:auto;font-size:12px}}
</style></head><body>
<h1>ProtoMind-Baby 長期対話学習レポート（JPN_LLM 幼児会話 + deepseek-v4.1-flash ライブ 160T）</h1>
<p>最終脳統計: <code>{html.escape(json.dumps(mind.stats(), ensure_ascii=False))}</code> | 保存先: <code>{html.escape(str(BRAIN_OUT))}</code></p>
<h2>Stage 1: JPN_LLM 幼児会話（1,400 ターン、空白除去生テキスト）発達推移</h2>
<table><tr><th>ターン</th><th>獲得語数</th><th>構文数</th><th>Held-out 文節分節 F1</th></tr>{s1_rows}</table>
<h2>Stage 2: 親役 LLM（deepseek-v4.1-flash）8 対象 × 20 巡回ライブ対話（費用 ${env.stats.list_cost_usd:.5f}, err=api:{env.stats.api_error}/parse:{env.stats.parse_error}/len:{env.stats.length_truncation}）</h2>
<table><tr><th>ターン</th><th>語数</th><th>構文数</th><th>概念数</th><th>性質ブロック数</th><th>分節 F1</th></tr>{s2_rows}</table>
<h2>対照（Stage 1 事前学習なし・Stage 2 のみ 160T）</h2>
<pre>{html.escape(json.dumps(report['ablation_no_pretraining_stage2_only'], ensure_ascii=False, indent=2))}</pre>
<h2>獲得された性質ブロック＆概念クラスタ</h2>
<pre>{html.escape(json.dumps({'blocks': blocks_dump, 'concept_clusters': clusters_learned, 'top_words_40': top_words, 'top_constructions_15': top_constructions}, ensure_ascii=False, indent=2))}</pre>
<h2>保存脳リロード後の対話プローブ</h2>
<table><tr><th>話者</th><th>入力</th><th>Baby 分節トークン</th><th>Baby 発話</th></tr>{probe_rows}</table>
</body></html>"""
    REPORT_HTML_OUT.write_text(html_doc, encoding="utf-8")
    print(f"[DONE] Saved brain -> {BRAIN_OUT}, report -> {REPORT_JSON_OUT}, html -> {REPORT_HTML_OUT} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
