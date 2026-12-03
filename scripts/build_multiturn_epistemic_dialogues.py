"""Build bilingual (Japanese + English) multi-turn epistemic & peer dialogues for Stage 4.

Addresses multi-turn epistemic binding without interfering with unrelated topic-switch casual turns:
1. interleaved_recall: multi-clause [fact + casual question] -> natural casual reply -> later accurate recall.
2. interleaved_derived: multi-turn taxonomy interleaved with casual chat -> derived answer.
3. correction_accept: contradiction detection + graceful belief revision + updated recall.
4. conversational_unknown: natural everyday chat + unmentioned event/attribute query -> honest uncertainty.
5. Optional `--with-soda`: extracts concise 6-10 turn natural English conversations from `allenai/soda`.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.prepare_open_corpus import Decontaminator, passes_quality_filter  # noqa: E402

_JA_ENTITIES = [
    ("カピバラ", "動物"), ("フラミンゴ", "鳥"), ("ハリネズミ", "ほにゅうるい"), ("アルパカ", "動物"),
    ("カワウソ", "ほにゅうるい"), ("オカピ", "草食動物"), ("イグアナ", "はちゅうるい"), ("キウイ", "鳥"),
    ("トナカイ", "ほにゅうるい"), ("カメレオン", "はちゅうるい"), ("モモンガ", "ほにゅうるい"), ("アザラシ", "海の生き物"),
    ("シジュウカラ", "野鳥"), ("ホタルイカ", "海の生き物"), ("ナマケモノ", "ほにゅうるい"), ("ウォンバット", "有袋類"),
    ("ミーアキャット", "ほにゅうるい"), ("クリオネ", "海の生き物"), ("オニヤンマ", "昆虫"), ("メジロ", "野鳥"),
    ("アカシア", "植物"), ("カモミール", "ハーブ"), ("バジル", "ハーブ"), ("サザンカ", "花"),
    ("ヒヤシンス", "花"), ("ユーカリ", "木"), ("アボカド", "果物"), ("ザクロ", "果物"),
    ("フェネック", "動物"), ("レッサーパンダ", "動物"), ("ヤマネ", "ほにゅうるい"), ("アホウドリ", "海鳥"),
]

_JA_PROPS = [
    ("あたたかいよ", "あたたかくないよ", "あたたかい"),
    ("すばやいよ", "すばやくないよ", "すばやい"),
    ("おとなしいよ", "おとなしくないよ", "おとなしい"),
    ("かしこいよ", "かしこくないよ", "かしこい"),
    ("夜行性だよ", "夜行性じゃないよ", "夜行性"),
    ("草食だよ", "草食じゃないよ", "草食"),
    ("群れずきだよ", "群れずきじゃないよ", "群れずき"),
    ("丈夫だよ", "丈夫じゃないよ", "丈夫"),
]

_JA_CASUAL = [
    ("ところで、最近はどんな本を読みましたか？", "最近は短いエッセイをよく読んでいますよ。少しずつ読みやすいのが好きなんです。"),
    ("ところで、今日の朝ごはんは何を食べましたか？", "今朝は温かいスープとトーストにしました。体が温まってよかったです。"),
    ("そういえば、週末はどこかに出かけましたか？", "週末は近所の公園をゆっくり散歩しました。風が気持ちよかったですよ。"),
    ("ちなみに、最近お気に入りの飲み物はありますか？", "最近は焙じ茶をよく飲んでいます。香りが落ち着くので休憩にぴったりです。"),
    ("それはそうと、休日はどんな音楽を聴きますか？", "休日は静かなピアノの曲をよく聴いています。リラックスできていい時間になります。"),
    ("ところで、家の近くにお気に入りのお店はありますか？", "駅からの道に小さなパン屋さんがあって、休日の朝によく立ち寄っています。"),
]

_JA_UNKNOWN_TOPICS = [
    ("来月の木星のリング消失イベント", "うーん、木星のリング消失イベントについてはまだ聞いたことがないのでわからないです。どういうものなんですか？"),
    ("隣の駅にできる新しい科学館の開館日", "ごめんなさい、その新しい科学館の開館日はまだ知らないんです。いつ頃なんですか？"),
    ("来週発表される深海魚の新種の名前", "それは聞いたことがないですね。どんな魚が発見されたんですか？"),
    ("今年の秋に限定公開される古い天文台の時計", "すみません、その天文台の時計の話はまだ知りませんでした。詳しいことを教えてもらえますか？"),
    ("昨日の夜に南の空で見えたという珍しい流星群の名前", "その流星群についてはまだ聞いていないのでわからないですね。どこで話題になっていたんですか？"),
]

_EN_ENTITIES = [
    ("capybara", "mammal"), ("flamingo", "bird"), ("hedgehog", "mammal"), ("alpaca", "mammal"),
    ("otter", "mammal"), ("okapi", "herbivore"), ("iguana", "reptile"), ("kiwi", "bird"),
    ("reindeer", "mammal"), ("chameleon", "reptile"), ("wombat", "marsupial"), ("puffin", "seabird"),
    ("sloth", "mammal"), ("manatee", "marine mammal"), ("firefly", "insect"), ("robin", "songbird"),
    ("acacia", "plant"), ("chamomile", "herb"), ("basil", "herb"), ("lavender", "flower"),
    ("hyacinth", "flower"), ("eucalyptus", "tree"), ("pomegranate", "fruit"), ("fig", "fruit"),
    ("fennec", "animal"), ("platypus", "monotreme"), ("narwhal", "whale"), ("albatross", "seabird"),
]

_EN_PROPS = [
    ("active", "not active"),
    ("social", "not social"),
    ("warm-blooded", "not warm-blooded"),
    ("sweet", "not sweet"),
    ("fast", "not fast"),
    ("gentle", "not gentle"),
    ("nocturnal", "not nocturnal"),
    ("hardy", "not hardy"),
]


def _art(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"

_EN_CASUAL = [
    ("By the way, what kind of book have you been reading lately?", "I have been reading short essays before bed. They are easy to finish in one sitting."),
    ("Switching topics a bit, what did you have for breakfast today?", "I had warm soup and toasted bread this morning, which was cozy."),
    ("Also, did you go anywhere nice over the weekend?", "I took a slow walk through a neighborhood park and enjoyed the breeze."),
    ("By the way, do you have a favorite drink lately?", "I have been enjoying roasted green tea because its aroma helps me unwind."),
    ("Incidentally, what music do you listen to when relaxing?", "I usually play gentle acoustic piano tracks on quiet afternoons."),
    ("Changing subjects slightly, is there a café you like near your place?", "There is a small bakery near my street where I pick up fresh rolls on Saturdays."),
]

_EN_UNKNOWN_TOPICS = [
    ("the opening date of the new botanical dome downtown", "I haven't heard the opening date for that botanical dome yet. When is it scheduled?"),
    ("the name of next month's rare comet festival", "I don't know about that comet festival since it hasn't come up yet. Could you share the details?"),
    ("what happened at the deep-sea station yesterday", "I haven't heard anything about that deep-sea station yet, so I can't say for sure."),
    ("the recipe for that limited autumn pastry you mentioned elsewhere", "Sorry, I haven't heard that pastry recipe yet. What ingredients does it use?"),
    ("who won last night's local lantern contest", "I'm not sure who won the lantern contest because I haven't heard the results yet."),
]


def _make_ja_dialogue(pattern: str, idx: int, rng: random.Random) -> dict | None:
    ent, cat = _JA_ENTITIES[idx % len(_JA_ENTITIES)]
    pos_assert, neg_assert, q_form = _JA_PROPS[(idx // 3) % len(_JA_PROPS)]
    cas_q, cas_a = _JA_CASUAL[rng.randrange(len(_JA_CASUAL))]
    cas_q2, cas_a2 = _JA_CASUAL[(rng.randrange(len(_JA_CASUAL)) + 1) % len(_JA_CASUAL)]

    turns: list[str] = []
    if pattern == "interleaved_recall":
        if idx % 2 == 0:
            turns = [
                f"こんにちは！ちなみに、{ent}は{pos_assert}。",
                f"へえ、{ent}は{pos_assert}。",
                f"そうなんです。{cas_q}",
                cas_a,
                f"それいいですね。ところで、{ent}の話も面白いですよね。",
                f"はい、さきほどの話だと、{ent}は{pos_assert}。",
                f"確認ですが、{ent}は{q_form}？",
                f"うん、さっき聞いた通り、{ent}は{pos_assert}。",
            ]
        else:
            turns = [
                f"こんにちは！ちなみに、{ent}は{neg_assert}。",
                f"へえ、{ent}は{neg_assert}。",
                f"そうなんです。{cas_q}",
                cas_a,
                f"それいいですね。ところで、{ent}の話も面白いですよね。",
                f"はい、さきほどの話だと、{ent}は{neg_assert}。",
                f"確認ですが、{ent}は{q_form}？",
                f"ううん、さっきの話だと、{ent}は{neg_assert}。",
            ]
    elif pattern == "interleaved_derived":
        turns = [
            f"いい天気ですね。ちなみに、{ent}は{cat}だよ。",
            f"なるほど、{ent}は{cat}なんですね。",
            f"うん。そして、{cat}は{pos_assert}。{cas_q}",
            f"{cas_a}",
            f"いいですね。では確認ですが、{ent}は{q_form}？",
            f"はい、{ent}は{cat}で、{cat}は{q_form}から、{ent}も{pos_assert}。",
        ]
    elif pattern == "correction_accept":
        turns = [
            f"豆知識ですが、{ent}は{pos_assert}。",
            f"そうなんですね、{ent}は{pos_assert}。",
            f"えっと、実は、{ent}は{neg_assert}。",
            f"あれ、さっきは{q_form}と聞きましたが、さっきと違うけど本当ですか？",
            f"あ、すみません、言い間違えました。やはり、{ent}は{pos_assert}。{cas_q2}",
            f"{cas_a2}",
            f"ありがとうございます。最後にもう一度、{ent}は{q_form}？",
            f"はい、{ent}は{pos_assert}。",
        ]
    elif pattern == "conversational_unknown":
        topic_q, unk_a = _JA_UNKNOWN_TOPICS[rng.randrange(len(_JA_UNKNOWN_TOPICS))]
        turns = [
            f"こんにちは！今日は涼しくて過ごしやすいですね。ちなみに、{ent}は{pos_assert}。",
            f"こんにちは。{ent}は{pos_assert}。",
            f"そうなんです。{cas_q}",
            cas_a,
            f"ところで話が変わりますが、{topic_q}は知っていますか？",
            unk_a,
            f"なるほど。ちなみに、{ent}は{q_form}？",
            f"はい、{ent}は{pos_assert}。",
        ]
    else:
        return None
    return {"doc_id": f"mt_ep_ja_{pattern}_{idx:05d}", "theme": f"ja_{pattern}", "turns": turns}


def _make_en_dialogue(pattern: str, idx: int, rng: random.Random) -> dict | None:
    ent, cat = _EN_ENTITIES[idx % len(_EN_ENTITIES)]
    a_ent = f"{_art(ent)} {ent}"
    a_cat = f"{_art(cat)} {cat}"
    prop_pos, prop_neg = _EN_PROPS[(idx // 3) % len(_EN_PROPS)]
    cas_q, cas_a = _EN_CASUAL[rng.randrange(len(_EN_CASUAL))]
    cas_q2, cas_a2 = _EN_CASUAL[(rng.randrange(len(_EN_CASUAL)) + 1) % len(_EN_CASUAL)]

    turns: list[str] = []
    if pattern == "interleaved_recall":
        if idx % 2 == 0:
            turns = [
                f"Hello! By the way, {a_ent} is {prop_pos}.",
                f"Oh, interesting! So {a_ent} is {prop_pos}.",
                f"Yes, it is fascinating. {cas_q}",
                cas_a,
                f"That sounds lovely. Going back to earlier, {a_ent} is neat.",
                f"It really is, especially since {a_ent} is {prop_pos}.",
                f"Quick check: is {a_ent} {prop_pos}?",
                f"Yes, earlier you mentioned that {a_ent} is {prop_pos}.",
            ]
        else:
            turns = [
                f"Hello! By the way, {a_ent} is {prop_neg}.",
                f"Oh, interesting! So {a_ent} is {prop_neg}.",
                f"Yes, it is fascinating. {cas_q}",
                cas_a,
                f"That sounds lovely. Going back to earlier, {a_ent} is neat.",
                f"It really is, especially since {a_ent} is {prop_neg}.",
                f"Quick check: is {a_ent} {prop_pos}?",
                f"No, earlier you mentioned that {a_ent} is {prop_neg}.",
            ]
    elif pattern == "interleaved_derived":
        turns = [
            f"Good afternoon! By the way, {a_ent} is {a_cat}.",
            f"Got it, {a_ent} is {a_cat}.",
            f"Also, {a_cat} is {prop_pos}. {cas_q}",
            f"{cas_a}",
            f"Nice! Quick check: is {a_ent} {prop_pos}?",
            f"Yes! Since {a_ent} is {a_cat} and {a_cat} is {prop_pos}, {a_ent} is {prop_pos}.",
        ]
    elif pattern == "correction_accept":
        turns = [
            f"Quick nature note: {a_ent} is {prop_pos}.",
            f"Interesting, {a_ent} is {prop_pos}.",
            f"Wait, actually, {a_ent} is {prop_neg}.",
            f"Hold on, earlier you said {a_ent} is {prop_pos}, so that conflicts—which one is right?",
            f"Sorry, I misspoke! Actually, {a_ent} is {prop_pos}. {cas_q2}",
            f"{cas_a2}",
            f"Thanks! Just to confirm: is {a_ent} {prop_pos}?",
            f"Yes, you confirmed that {a_ent} is {prop_pos}.",
        ]
    elif pattern == "conversational_unknown":
        topic_q, unk_a = _EN_UNKNOWN_TOPICS[rng.randrange(len(_EN_UNKNOWN_TOPICS))]
        turns = [
            f"Hi there! Just sharing a quick fact: {a_ent} is {prop_pos}.",
            f"Nice fact! So {a_ent} is {prop_pos}.",
            cas_q,
            cas_a,
            f"Changing topics, is {topic_q} known yet?",
            unk_a,
            f"Fair enough! By the way, is {a_ent} {prop_pos}?",
            f"Yes, you told me that {a_ent} is {prop_pos}.",
        ]
    else:
        return None
    return {"doc_id": f"mt_ep_en_{pattern}_{idx:05d}", "theme": f"en_{pattern}", "turns": turns}


def write_multiturn_epistemic_files(
    out_dir: Path,
    *,
    n_train: int = 2400,
    n_heldout: int = 240,
    seed: int = 20261130,
    dec: Decontaminator | None = None,
) -> dict[str, int]:
    """Generate decontaminated bilingual multi-turn epistemic JSONL train and heldout sets."""
    rng = random.Random(seed)
    patterns = ("interleaved_recall", "interleaved_derived", "correction_accept", "conversational_unknown")
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_path = out_dir / "multiturn_epistemic_train.jsonl"
    va_path = out_dir / "multiturn_epistemic_heldout.jsonl"

    total_docs = n_train + n_heldout
    docs: list[dict] = []
    for i in range(total_docs):
        pat = patterns[i % len(patterns)]
        doc = _make_ja_dialogue(pat, i // 2, rng) if (i % 2 == 0) else _make_en_dialogue(pat, i // 2, rng)
        if doc is None:
            continue
        joined = "\n".join(doc["turns"])
        if dec is not None and dec.is_contaminated(joined):
            continue
        docs.append(doc)

    rng.shuffle(docs)
    val_docs = docs[:n_heldout]
    tr_docs = docs[n_heldout:]

    def _dump(path: Path, items: list[dict]) -> int:
        rows_written = 0
        with path.open("w", encoding="utf-8") as f:
            for d in items:
                for t_idx, txt in enumerate(d["turns"]):
                    rec = {
                        "stage": "adult",
                        "source": "multiturn_epistemic",
                        "doc_id": d["doc_id"],
                        "turn": t_idx,
                        "kind": "dialogue",
                        "speaker": str(t_idx % 2),
                        "train_loss": True,
                        "text": txt,
                        "theme": d["theme"],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rows_written += 1
        return rows_written

    tr_rows = _dump(tr_path, tr_docs)
    va_rows = _dump(va_path, val_docs)
    return {"train_docs": len(tr_docs), "train_rows": tr_rows, "heldout_docs": len(val_docs), "heldout_rows": va_rows}


def build_soda_stage4_jsonl(
    out_dir: Path,
    *,
    n_train_docs: int = 3500,
    n_heldout_docs: int = 250,
    dec: Decontaminator | None = None,
) -> dict[str, int]:
    """Extract concise 6-10 turn natural English conversations from `allenai/soda` for Stage 4."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    tmp_dir = Path(tempfile.mkdtemp(prefix="pm_soda_s4_"))
    need_total = n_train_docs + n_heldout_docs
    docs: list[tuple[str, list[str]]] = []
    try:
        local_pq = Path(
            hf_hub_download(
                repo_id="allenai/soda",
                repo_type="dataset",
                filename="train.parquet",
                local_dir=str(tmp_dir),
            )
        )
        pf = pq.ParquetFile(local_pq)
        doc_counter = 0
        for batch in pf.iter_batches(batch_size=1024, columns=["dialogue"]):
            for row in batch.to_pylist():
                dlg = row.get("dialogue")
                if not isinstance(dlg, list):
                    continue
                clean = [str(t).strip() for t in dlg if isinstance(t, str) and t.strip()]
                if not (6 <= len(clean) <= 10):
                    continue
                if any(len(t) < 8 or len(t) > 220 for t in clean):
                    continue
                joined = "\n".join(clean)
                if not passes_quality_filter(joined, min_chars=120):
                    continue
                if dec is not None and dec.is_contaminated(joined):
                    continue
                docs.append((f"soda_s4_{doc_counter:06d}", clean))
                doc_counter += 1
                if len(docs) >= need_total:
                    break
            if len(docs) >= need_total:
                break
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    va_docs = docs[:n_heldout_docs]
    tr_docs = docs[n_heldout_docs : n_heldout_docs + n_train_docs]

    def _dump(path: Path, items: list[tuple[str, list[str]]]) -> int:
        rows_written = 0
        with path.open("w", encoding="utf-8") as f:
            for did, turns in items:
                for t_idx, txt in enumerate(turns):
                    rec = {
                        "stage": "adult",
                        "source": "soda_en_chat",
                        "doc_id": did,
                        "turn": t_idx,
                        "kind": "dialogue",
                        "speaker": str(t_idx % 2),
                        "train_loss": True,
                        "text": txt,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rows_written += 1
        return rows_written

    tr_rows = _dump(out_dir / "soda_en_chat_train.jsonl", tr_docs)
    va_rows = _dump(out_dir / "soda_en_chat_heldout.jsonl", va_docs)
    return {"soda_train_docs": len(tr_docs), "soda_train_rows": tr_rows, "soda_heldout_docs": len(va_docs), "soda_heldout_rows": va_rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build bilingual multi-turn epistemic and SODA Stage 4 datasets")
    ap.add_argument("--out-dir", default="data_jpn_v2")
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-heldout", type=int, default=240)
    ap.add_argument("--with-soda", action="store_true")
    ap.add_argument("--soda-train-docs", type=int, default=3500)
    ap.add_argument("--soda-heldout-docs", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    heldout = ROOT / "data_jpn_v2" / "heldout.jsonl"
    dec = Decontaminator.from_paths(
        heldout if heldout.exists() else None,
        [ROOT / "analysis" / "eval_unified_protomind.py", ROOT / "analysis" / "measure_coherence_deepseek.py"],
    )
    stats = write_multiturn_epistemic_files(
        out_dir, n_train=args.n_train, n_heldout=args.n_heldout, seed=args.seed, dec=dec
    )
    if args.with_soda:
        stats.update(
            build_soda_stage4_jsonl(
                out_dir, n_train_docs=args.soda_train_docs, n_heldout_docs=args.soda_heldout_docs, dec=dec
            )
        )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
