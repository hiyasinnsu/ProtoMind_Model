"""Talk with ProtoMind (docs/designs/unified_protomind_plan.md).

Run:  python chat_protomind.py            (uses the trained parts in runs/protomind_dialogue/)
      python chat_protomind.py --think    (also shows what ProtoMind decided and why)
Type a line in Japanese (hiragana works best for now). Empty line or "おわり" ends the talk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train_protomind_dialogue import OUT, build_agent, load_agent  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--think", action="store_true")
    args = ap.parse_args()
    agent = load_agent(OUT) if (OUT / "region_model.pt").exists() else build_agent()
    print("ProtoMind: はなしかけてね。（おわるときは、からのぎょうか「おわり」）")
    while True:
        try:
            line = input("あなた: ").strip()
        except EOFError:
            break
        if not line or line == "おわり":
            break
        reply = agent.respond(line)
        print("ProtoMind:", reply)
        if args.think:
            for d, opt in agent.last:
                print(f"  （考え: {d.state} / {d.intent} / 確信 {d.confidence:.2f} / 根拠 {d.evidence}）")
            cm = agent.mind.concepts
            for c in dict.fromkeys(r[0] for r in cm.rows):
                sim = "、".join(f"{o}（共通 {n}）" for o, n in cm.similar(c)) or "なし"
                print(f"  （概念: {c} = {' / '.join(cm.describe(c))}　似ている概念: {sim}）")


if __name__ == "__main__":
    main()
