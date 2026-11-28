"""Interactive CLI for ProtoMind-Baby (`chat_baby_mind.py`).

Commands:
  /brain   - Show cognitive inventory counts
  /words   - Show discovered WORD & CANDIDATE lists
  /grammar - Show top learned constructions
  /blocks  - Show discovered property partition blocks
  /events  - Show recent SituationEvents
  /save <path> - Save brain JSON state
  /load <path> - Load brain JSON state
  /reset   - Reset to empty infant state
  /quit    - Exit
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baby_mind.developmental_mind import BabyMind


def handle_command(mind: BabyMind, line: str) -> tuple[BabyMind, str, bool]:
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/quit", "/exit"}:
        return mind, "bye", True
    if cmd == "/brain":
        return mind, str(mind.stats()), False
    if cmd == "/words":
        return mind, f"WORDS={sorted(mind.segmenter.words)}\nCANDS={sorted(mind.segmenter.candidates)}", False
    if cmd == "/grammar":
        rows = [
            f"{c.cid} (sup={c.support_count}): {' '.join(c.pattern)}"
            for c in sorted(mind.grammar.constructions.values(), key=lambda x: -x.support_count)[:15]
        ]
        return mind, "\n".join(rows) if rows else "(no constructions yet)", False
    if cmd == "/blocks":
        rows = [f"B{bid}: {sorted(elems)}" for bid, elems in sorted(mind.lattice.blocks.items())]
        return mind, "\n".join(rows) if rows else "(no blocks yet)", False
    if cmd == "/events":
        rows = [
            f"t={e.turn} pol={e.polarity:+d} core={list(e.core_slots)} ctx={e.context_bindings}"
            for e in mind.memory.events[-15:]
        ]
        return mind, "\n".join(rows) if rows else "(no events yet)", False
    if cmd == "/save":
        tgt = arg or "runs/baby_brain.json"
        mind.save_brain(tgt)
        return mind, f"saved -> {tgt}", False
    if cmd == "/load":
        tgt = arg or "runs/baby_brain.json"
        loaded = BabyMind.load_brain(tgt)
        return loaded, f"loaded <- {tgt} {loaded.stats()}", False
    if cmd == "/reset":
        fresh = BabyMind()
        return fresh, f"reset -> {fresh.stats()}", False
    return mind, f"unknown command: {cmd}", False


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive ProtoMind-Baby CLI")
    parser.add_argument("--speaker", default="user", help="Default speaker_id metadata")
    parser.add_argument("--load", default=None, help="Optional initial brain JSON path")
    args = parser.parse_args()

    mind = BabyMind.load_brain(args.load) if args.load else BabyMind()
    print(f"ProtoMind-Baby ready {mind.stats()} (commands: /brain /words /grammar /blocks /events /save /load /reset /quit)")
    while True:
        try:
            line = input(f"[{args.speaker}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            mind, msg, should_exit = handle_command(mind, line)
            print(msg)
            if should_exit:
                break
            continue
        res = mind.hear(line, speaker_id=args.speaker)
        print(f"[baby] {res.utterance}")


if __name__ == "__main__":
    main()
