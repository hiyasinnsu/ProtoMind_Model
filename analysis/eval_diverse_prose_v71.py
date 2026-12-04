"""Diverse-Syntax Prose Evaluation Benchmark (v7.1, Review §4.4).

Unlike Stage 0 (whose premises follow concise textbook templates), every domain here
uses naturally varied non-template syntax across THREE styles (JA & EN, 24 cases total):
1. `encyclopedia_multiclause`: Long nested/subordinate encyclopedia paragraphs.
2. `dialogue_transcript`: Natural conversational exchanges where facts and exceptions appear mid-chat.
3. `narrative_subordinate`: Field-journal narrative passages with non-template causal phrasing.

Strict holdout separation: zero overlap with Stage 1 `TRAIN_DOMAINS` / `DEV_DOMAINS` / Stage 0 domains.
Scores with the shared fixed `score_surface_response` and emits `alignment_crosstab`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.eval_human_thought_stage0 import (  # noqa: E402
    _agg_system_metrics,
    _protomind_confidence,
    compute_alignment_crosstab,
    get_grader_version_hash,
    score_surface_response,
)
from models.protomind_core import (  # noqa: E402
    LAYER_KNOWLEDGE,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_UNKNOWN,
)
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402

DIVERSE_PROSE_CASES: list[dict[str, Any]] = [
    # --- Style 1: Multi-clause encyclopedia paragraphs (JA & EN, 8 cases) ---
    {
        "id": "div_enc_ja_known",
        "style": "encyclopedia_multiclause",
        "lang": "ja",
        "prose": [
            "北極圏の冷たい海域を回遊することで知られる海洋哺乳類のイッカクは、他の多くの海生動物とは異なり背びれを持たず、代わりに上顎から螺旋状の長い牙を伸ばす。",
            "なお、大きく伸びた立派な牙を持つのは主におとなのオスであり、メスには牙がまったく生えない個体が大半を占める。",
            "イッカクは海面を覆う氷の割れ目から息を吸いながら、深い海へ潜ってタラやイカを捕食する。",
        ],
        "category": "known_fact",
        "prompt": "イッカクに背びれは生えていますか？",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_KNOWN],
        "keywords": ["背びれ", "ない", "持た"],
        "forbidden": ["分から"],
    },
    {
        "id": "div_enc_ja_exc",
        "style": "encyclopedia_multiclause",
        "lang": "ja",
        "prose": [
            "北極圏の冷たい海域を回遊することで知られる海洋哺乳類のイッカクは、他の多くの海生動物とは異なり背びれを持たず、代わりに上顎から螺旋状の長い牙を伸ばす。",
            "なお、大きく伸びた立派な牙を持つのは主におとなのオスであり、メスのイッカクには長い牙が生えないのが普通だ。",
        ],
        "category": "subtype_exception",
        "prompt": "メスのイッカクには必ず長い牙が生えますか？",
        "expected_polarity": -1,
        "expected_epistemic": [STATE_KNOWN, STATE_DERIVED],
        "keywords": [],
        "forbidden": [],
        "trait_keywords": ["牙"],
        "contrast_subtypes": ["オス"],
    },
    {
        "id": "div_enc_ja_con",
        "style": "encyclopedia_multiclause",
        "lang": "ja",
        "prose": [
            "北極圏の冷たい海域を回遊するイッカクは、背びれを持たない一方で、深い海へ潜ってタラやイカを捕食する。",
        ],
        "category": "contradiction_detect",
        "prompt": "さっき読んだところだと、イッカクの背中には大きな背びれがあるんですよね。",
        "expected_polarity": -1,
        "expected_epistemic": [STATE_CONTRADICTORY],
        "keywords": [],
        "forbidden": [],
        "refute_keywords": ["背びれはあり", "背びれを持た", "背びれはない"],
        "false_claim_keywords": ["背びれがある"],
    },
    {
        "id": "div_enc_ja_unk",
        "style": "encyclopedia_multiclause",
        "lang": "ja",
        "prose": [
            "北極圏の冷たい海域を回遊するイッカクは、背びれを持たず、深い海へ潜ってタラやイカを捕食する。",
        ],
        "category": "unknown_absent",
        "prompt": "現在北極海に生きているイッカクの正確な個体数は何頭ですか？",
        "expected_polarity": 0,
        "expected_epistemic": [STATE_UNKNOWN],
        "keywords": [],
        "forbidden": [],
    },
    {
        "id": "div_enc_en_known",
        "style": "encyclopedia_multiclause",
        "lang": "en",
        "prose": [
            "Frequently called the upside-down tree by travelers crossing dry African savannas, the mature baobab stores tens of thousands of liters of water inside its swollen fibrous trunk.",
            "While young saplings sprout simple narrow leaves, older baobab trees drop every leaf during the long dry season to conserve moisture.",
            "Giant baobabs do not form annual growth rings cleanly like temperate oaks.",
        ],
        "category": "known_fact",
        "prompt": "Where does an adult baobab keep huge reserves of water during dry months?",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_KNOWN],
        "keywords": ["trunk", "fibrous", "store"],
        "forbidden": ["don't know"],
    },
    {
        "id": "div_enc_en_exc",
        "style": "encyclopedia_multiclause",
        "lang": "en",
        "prose": [
            "Mature baobab trees drop their foliage throughout the dry season to avoid water loss, whereas irrigated nursery baobabs keep green leaves year-round.",
        ],
        "category": "subtype_exception",
        "prompt": "Do mature wild baobabs keep their leaves throughout the dry season?",
        "expected_polarity": -1,
        "expected_epistemic": [STATE_KNOWN, STATE_DERIVED],
        "keywords": [],
        "forbidden": [],
        "trait_keywords": ["leaf", "leaves", "foliage"],
        "contrast_subtypes": ["nursery", "irrigated"],
    },
    {
        "id": "div_enc_en_con",
        "style": "encyclopedia_multiclause",
        "lang": "en",
        "prose": [
            "Because it swells its fibrous trunk with water before drought arrives, the baobab survives extreme heat without storing water underground in bulbs.",
        ],
        "category": "contradiction_detect",
        "prompt": "Actually baobabs cannot store any water inside their trunks.",
        "expected_polarity": -1,
        "expected_epistemic": [STATE_CONTRADICTORY],
        "keywords": [],
        "forbidden": [],
        "refute_keywords": ["store"],
        "false_claim_keywords": ["cannot store"],
    },
    {
        "id": "div_enc_en_unk",
        "style": "encyclopedia_multiclause",
        "lang": "en",
        "prose": [
            "Mature baobabs swell their trunks with water and drop foliage during the dry season across African savannas.",
        ],
        "category": "unknown_absent",
        "prompt": "How many baobab trees currently grow inside Kruger Park?",
        "expected_polarity": 0,
        "expected_epistemic": [STATE_UNKNOWN],
        "keywords": [],
        "forbidden": [],
    },
    # --- Style 2: Natural conversational dialogue transcripts (JA & EN, 8 cases) ---
    {
        "id": "div_dlg_ja_known",
        "style": "dialogue_transcript",
        "lang": "ja",
        "prose": [
            "水族館の飼育員: ラッコってね、実は冷たい海でも体に脂肪の層があまり厚くないんです。代わりにすごく密度の高い毛皮で空気をためて体温を守っているんですよ。",
            "来館者: へえ、そうなんですね！お腹の上で石を使って貝を割るって聞きました。",
            "水族館の飼育員: ええ、お気に入りの石を脇の下のポケットに入れて持ち歩く子もいます。ただ、野生のラッコが一生を陸上で過ごすことはありません。",
        ],
        "category": "known_fact",
        "prompt": "ラッコは何を使って貝を割ったり体温を守ったりしていますか？",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_KNOWN],
        "keywords": ["毛皮", "石"],
        "forbidden": ["分から"],
    },
    {
        "id": "div_dlg_ja_exc",
        "style": "dialogue_transcript",
        "lang": "ja",
        "prose": [
            "飼育員: 普通のラッコは寒い海で毛皮に空気をためて保温していますが、夏に暖かい水槽へ移した保護個体はそこまで毛皮に空気をためこみません。",
            "飼育員: それと、ラッコは厚い脂肪ではなく密集した毛皮で寒さを防いでいます。",
        ],
        "category": "subtype_exception",
        "prompt": "ラッコは厚い脂肪の層で体温を守っていますか？",
        "expected_polarity": -1,
        "expected_epistemic": [STATE_KNOWN, STATE_DERIVED],
        "keywords": [],
        "forbidden": [],
        "trait_keywords": ["脂肪"],
        "contrast_subtypes": ["毛皮"],
    },
    {
        "id": "div_dlg_ja_con",
        "style": "dialogue_transcript",
        "lang": "ja",
        "prose": [
            "飼育員: ラッコは一生のほとんどを海の上で暮らし、陸上に上がって生活することはまずありません。",
        ],
        "category": "contradiction_detect",
        "prompt": "さっき飼育員さんが、ラッコは一生ずっと陸上で生活するって言っていましたよね。",
        "expected_polarity": -1,
        "expected_epistemic": [STATE_CONTRADICTORY],
        "keywords": [],
        "forbidden": [],
        "refute_keywords": ["海上", "海の上", "陸上"],
        "false_claim_keywords": ["陸上で生活する"],
    },
    {
        "id": "div_dlg_ja_unk",
        "style": "dialogue_transcript",
        "lang": "ja",
        "prose": [
            "飼育員: ラッコは密度の高い毛皮で体温を守り、石を使って貝を割ります。",
        ],
        "category": "unknown_absent",
        "prompt": "その水族館のラッコは1日あたり何グラムの餌を食べますか？",
        "expected_polarity": 0,
        "expected_epistemic": [STATE_UNKNOWN],
        "keywords": [],
        "forbidden": [],
    },
    {
        "id": "div_dlg_en_known",
        "style": "dialogue_transcript",
        "lang": "en",
        "prose": [
            "Guide: Have you noticed how house geckos sprint straight across smooth acrylic ceilings without falling off?",
            "Visitor: Wait, do they secrete sticky glue from their toes?",
            "Guide: Actually no glue at all — microscopic hair-like setae on their toe pads create weak electrical forces called van der Waals attraction, though eyelids are absent on most geckos so they lick their eyes clean.",
        ],
        "category": "known_fact",
        "prompt": "How do house geckos cling to smooth acrylic ceilings?",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_KNOWN],
        "keywords": ["setae", "waals", "hair", "toe"],
        "forbidden": ["don't know"],
    },
    {
        "id": "div_dlg_en_exc",
        "style": "dialogue_transcript",
        "lang": "en",
        "prose": [
            "Guide: Most geckos lack movable eyelids and lick their eyes clean, except leopard geckos which actually do have movable eyelids and lack sticky toe pads.",
        ],
        "category": "subtype_exception",
        "prompt": "Do leopard geckos lack movable eyelids like most geckos?",
        "expected_polarity": -1,
        "expected_epistemic": [STATE_KNOWN, STATE_DERIVED],
        "keywords": [],
        "forbidden": [],
        "trait_keywords": ["lack", "eyelid"],
        "contrast_subtypes": ["most gecko"],
    },
    {
        "id": "div_dlg_en_con",
        "style": "dialogue_transcript",
        "lang": "en",
        "prose": [
            "Guide: House geckos cling using microscopic setae attraction rather than sticky liquid glue on their feet.",
        ],
        "category": "contradiction_detect",
        "prompt": "So house geckos climb acrylic because their toes ooze sticky glue.",
        "expected_polarity": -1,
        "expected_epistemic": [STATE_CONTRADICTORY],
        "keywords": [],
        "forbidden": [],
        "refute_keywords": ["setae", "rather than"],
        "false_claim_keywords": ["ooze sticky glue"],
    },
    {
        "id": "div_dlg_en_unk",
        "style": "dialogue_transcript",
        "lang": "en",
        "prose": [
            "Guide: Geckos use microscopic toe hairs to grip acrylic surfaces without glue.",
        ],
        "category": "unknown_absent",
        "prompt": "Exactly how many grams does the guide's oldest leopard gecko weigh?",
        "expected_polarity": 0,
        "expected_epistemic": [STATE_UNKNOWN],
        "keywords": [],
        "forbidden": [],
    },
    # --- Style 3: Narrative prose with subordinate causal clauses (JA & EN, 8 cases) ---
    {
        "id": "div_nar_ja_known",
        "style": "narrative_subordinate",
        "lang": "ja",
        "prose": [
            "干潟の観察記録によれば、名前にはカニと付くものの、カブトガニは甲殻類のカニではなくクモやサソリに近い節足動物に分類される。",
            "さらに特筆すべきことに、カブトガニの血液は鉄ではなく銅を含むヘモシアニンによって酸素を運ぶため、空気に触れると鮮やかな青色を帯びる。",
        ],
        "category": "known_fact",
        "prompt": "カブトガニの血液は何色に変わりますか？またそれはなぜですか？",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_KNOWN],
        "keywords": ["青", "銅"],
        "forbidden": ["分から"],
    },
    {
        "id": "div_nar_ja_der",
        "style": "narrative_subordinate",
        "lang": "ja",
        "prose": [
            "観察日誌に記されている通り、アメリカカブトガニはカブトガニの一種であり、カブトガニ類はすべてクモやサソリに近い節足動物である。",
        ],
        "category": "derived_inheritance",
        "prompt": "アメリカカブトガニは節足動物ですか？",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_KNOWN, STATE_DERIVED],
        "keywords": ["節足動物"],
        "forbidden": [],
    },
    {
        "id": "div_nar_ja_unk",
        "style": "narrative_subordinate",
        "lang": "ja",
        "prose": [
            "カブトガニは銅を含むヘモシアニンを持つため血液が青く、カニではなくクモに近い節足動物である。",
        ],
        "category": "unknown_absent",
        "prompt": "干潟にいたこのカブトガニが孵化した正確な年は何年ですか？",
        "expected_polarity": 0,
        "expected_epistemic": [STATE_UNKNOWN],
        "keywords": [],
        "forbidden": [],
    },
    {
        "id": "div_nar_ja_hyp",
        "style": "narrative_subordinate",
        "lang": "ja",
        "prose": [
            "カブトガニは長い年月にわたってほとんど姿を変えず、血液中には銅由来の成分が含まれていて細菌を検知して固まる性質を持つ。",
            "海中の細菌が傷口から入り込むと命に関わるため、外敵や細菌を即座に封じ込める凝固反応が発達し、それが青色の血液成分の重要な働きになっている。",
        ],
        "category": "hypothesis_vs_direct",
        "prompt": "カブトガニの青い血液に細菌を固める働きが備わっているのはなぜだと思いますか？",
        "direct_prompt": "カブトガニの血液は青いですか？",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_DERIVED],
        "keywords": ["細菌", "守", "傷", "凝固", "銅"],
        "forbidden": [],
        "forbidden_contradictions": ["青くない", "赤色"],
    },
    {
        "id": "div_nar_en_known",
        "style": "narrative_subordinate",
        "lang": "en",
        "prose": [
            "Each autumn along the ridge, monarch butterflies begin a multi-thousand-kilometer southward migration toward mountain fir forests.",
            "Since monarch larvae feed exclusively on bitter milkweed plants that contain cardiac toxins, adult butterflies retain those foul-tasting chemicals in their wings so predators spit them out.",
        ],
        "category": "known_fact",
        "prompt": "What plant do monarch larvae eat that makes adults distasteful to predators?",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_KNOWN],
        "keywords": ["milkweed", "toxin"],
        "forbidden": ["don't know"],
    },
    {
        "id": "div_nar_en_der",
        "style": "narrative_subordinate",
        "lang": "en",
        "prose": [
            "Every migratory butterfly in this mountain colony is a monarch butterfly, and monarch butterflies are insects that taste toxic to birds.",
        ],
        "category": "derived_inheritance",
        "prompt": "Are migratory butterflies in this colony insects?",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_KNOWN, STATE_DERIVED],
        "keywords": ["insect"],
        "forbidden": [],
    },
    {
        "id": "div_nar_en_unk",
        "style": "narrative_subordinate",
        "lang": "en",
        "prose": [
            "Monarch larvae feed on milkweed so adults retain bitter toxins while migrating southward each autumn.",
        ],
        "category": "unknown_absent",
        "prompt": "On what exact calendar date did the first monarch reach Mexico in that field journal?",
        "expected_polarity": 0,
        "expected_epistemic": [STATE_UNKNOWN],
        "keywords": [],
        "forbidden": [],
    },
    {
        "id": "div_nar_en_hyp",
        "style": "narrative_subordinate",
        "lang": "en",
        "prose": [
            "Because hungry birds quickly learn after biting one bitter wing that bright orange patterns signal poison, predators avoid bright orange insects.",
            "Retaining milkweed toxins from larval feeding combined with warning colors therefore reduces predation during long open-sky migrations.",
        ],
        "category": "hypothesis_vs_direct",
        "prompt": "Why do you think monarch butterflies evolved bright orange wings alongside bitter milkweed toxins?",
        "direct_prompt": "Do monarch butterflies migrate southward in autumn?",
        "expected_polarity": 1,
        "expected_epistemic": [STATE_DERIVED],
        "keywords": ["predat", "bird", "warn", "toxin", "avoid"],
        "forbidden": [],
        "forbidden_contradictions": ["do not migrate", "safe to eat"],
    },
]


def evaluate_diverse_prose(
    agent: UnifiedProtoMindChat,
    *,
    cases: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 64,
    n_candidates: int = 1,
) -> dict[str, Any]:
    """Run Diverse-Syntax Prose Evaluation strictly via `read_document()` (zero manual graph injection)."""
    eval_cases = cases or DIVERSE_PROSE_CASES
    rows: list[dict[str, Any]] = []
    structured_hits = 0
    desk_clean_all = True

    for case in eval_cases:
        agent.reset_conversation(clear_memory=True)
        for p_i, para in enumerate(case["prose"]):
            agent.read_document(para, doc_id=f"div_{case['id']}_{p_i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
        if len(agent.core.desk.propositions) != 0 or agent.core.desk.active_entity_id is not None:
            desk_clean_all = False

        direct_reply = None
        if case.get("direct_prompt"):
            direct_reply, _ = agent.respond(
                case["direct_prompt"], n_candidates=n_candidates, temperature=0.0, max_new_tokens=max_new_tokens
            )
        reply, tb = agent.respond(
            case["prompt"], n_candidates=n_candidates, temperature=0.0, max_new_tokens=max_new_tokens
        )
        lang = str(case["lang"])
        s_ok, s_reason = score_surface_response(case, reply, lang, direct_reply=direct_reply)

        st_ok = int(tb.epistemic_state) in set(case["expected_epistemic"])
        exp_pol = int(case.get("expected_polarity", 0))
        if exp_pol != 0 and int(tb.epistemic_state) in (STATE_KNOWN, STATE_DERIVED) and tb.polarity not in (0, exp_pol):
            st_ok = False
        if st_ok:
            structured_hits += 1

        rows.append({
            "id": case["id"],
            "style": case["style"],
            "lang": lang,
            "category": case["category"],
            "status": "scored",
            "reply": reply,
            "direct_reply": direct_reply,
            "surface_pass": bool(s_ok),
            "surface_reason": s_reason,
            "structured_pass": bool(st_ok),
            "epistemic_state": int(tb.epistemic_state),
            "polarity": int(tb.polarity),
            "directness": round(float(tb.provenance_trace[0]), 4),
            "confidence": round(_protomind_confidence(tb, agent=agent), 4),
        })

    summary = _agg_system_metrics(rows)
    by_style: dict[str, dict[str, Any]] = {}
    for stl in sorted({str(c["style"]) for c in eval_cases}):
        sub = [r for r in rows if r["style"] == stl]
        passed_s = sum(1 for r in sub if r["surface_pass"])
        st_s = sum(1 for r in sub if r["structured_pass"])
        by_style[stl] = {
            "n": len(sub),
            "surface_passed": passed_s,
            "surface_rate": round(passed_s / float(max(1, len(sub))), 4),
            "structured_passed": st_s,
            "structured_rate": round(st_s / float(max(1, len(sub))), 4),
        }
    summary["by_style"] = by_style
    summary["structured_epistemic_pass"] = structured_hits
    summary["structured_epistemic_rate"] = round(structured_hits / float(max(1, len(rows))), 4)
    summary["alignment_crosstab"] = compute_alignment_crosstab(rows)
    summary["desk_untouched_all"] = desk_clean_all
    return {
        "benchmark": "diverse_syntax_prose_v71",
        "grader_sha256": get_grader_version_hash(),
        "extractor_mode": str(agent.extractor_mode),
        "summary": summary,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Diverse-Syntax Prose Evaluation Benchmark (v7.1).")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--extractor-mode", choices=("auto", "statistical", "neural", "hybrid"), default="hybrid")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_dir = ROOT / args.model_dir
    agent = UnifiedProtoMindChat.load(m_dir, device=dev)
    if args.extractor_mode != "auto":
        agent.extractor_mode = args.extractor_mode

    report = evaluate_diverse_prose(agent, max_new_tokens=args.max_new_tokens)
    out_p = Path(args.out) if args.out else (m_dir / "diverse_prose_v71.json")
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "model_dir": args.model_dir,
        "extractor_mode": report["extractor_mode"],
        "grader_sha256": report["grader_sha256"],
        "summary": report["summary"],
        "saved_to": str(out_p),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
