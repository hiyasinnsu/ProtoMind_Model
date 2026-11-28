"""Interactive chat with the Phase 12 v3 mind (text only; nothing is labelled).

Usage:
  python -X utf8 chat_v3.py                  # blank mind
  python -X utf8 chat_v3.py --load runs/p12v3_mind.pkl.gz
  python -X utf8 chat_v3.py --build          # learn the v3 development text first (parents' speech + descriptions)
Commands: /save [path]  /load [path]  /stats  /words <prefix>  /why  /quit
Everything you type that is not a command is heard (learn=True) and answered.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.dialogue_v3 import DialogueMind  # noqa: E402
from baby_mind.text_concepts import TextConceptMind  # noqa: E402

DEFAULT = ROOT / "runs" / "p12v3_mind.pkl.gz"


def build() -> TextConceptMind:
    v3 = ROOT / "data_phase12_v3"
    m = TextConceptMind()
    for t in json.loads((v3 / "seg_dev.json").read_text(encoding="utf-8"))["train"]:
        m.hear(t)
    for s in json.loads((v3 / "concept_text.json").read_text(encoding="utf-8"))["train"]:
        m.hear(s["text"])
    m.consolidate()
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=None)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    mind = TextConceptMind.load(args.load) if args.load else (build() if args.build else TextConceptMind())
    dm = DialogueMind(mind)
    print(f"v3 mind ready: {len(mind.concepts())} concepts, {mind.n_heard} sentences heard")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd == "/quit":
                break
            if cmd == "/save":
                print("saved", mind.save(arg or DEFAULT))
            elif cmd == "/load":
                mind = TextConceptMind.load(arg or DEFAULT)
                dm = DialogueMind(mind)
                print("loaded", len(mind.concepts()), "concepts")
            elif cmd == "/stats":
                print({"concepts": len(mind.concepts()), "heard": mind.n_heard, "marker": mind.alt.negative_marker()})
            elif cmd == "/words":
                print(sorted(w for w in mind.concepts() if w.startswith(arg))[:50])
            elif cmd == "/why":
                print(dm.last.judge if dm.last else None)
            else:
                print("unknown command")
            continue
        if dm.last is not None and dm.last.content:
            dm.learn_from_reply(line)  # what you say right after my claim may correct it
        r = dm.respond(line, learn=True)
        print(r.text)


if __name__ == "__main__":
    main()
