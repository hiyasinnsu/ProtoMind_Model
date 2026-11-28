"""Interactive CLI chat loop for ProtoMind-Concept (`chat_concept_mind.py`).

Supports `--backend mock|deepseek|ollama` and slash commands:
`/state`, `/hubs`, `/claims`, `/reset`, `/quit`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concept_mind.language_codec import MockLanguageCodec, OllamaQwenCodec, OpenCodeDeepSeekCodec
from concept_mind.workspace import ConceptMindWorkspace


def build_workspace(backend: str) -> ConceptMindWorkspace:
    if backend == "mock":
        return ConceptMindWorkspace(codec=MockLanguageCodec())
    if backend == "deepseek":
        return ConceptMindWorkspace(codec=OpenCodeDeepSeekCodec(model="deepseek-v4.1-flash", use_llm_mouth=True))
    if backend == "ollama":
        return ConceptMindWorkspace(codec=OllamaQwenCodec(model="qwen3.5:4b"))
    raise ValueError(f"Unsupported backend: {backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive ProtoMind-Concept CLI")
    parser.add_argument("--backend", choices=["mock", "deepseek", "ollama"], default="mock")
    args = parser.parse_args()

    ws = build_workspace(args.backend)
    print(f"ProtoMind-Concept CLI initialized (backend={args.backend}, hubs={len(ws.hubs.hubs)})")
    print("Commands: /state, /hubs, /claims, /reset, /quit")

    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        if line == "/quit":
            print("Bye.")
            break
        if line == "/reset":
            ws.reset_episode()
            print(f"[reset] hubs={len(ws.hubs.hubs)}, claims=0")
            continue
        if line == "/state":
            print(f"[state] turns={ws.turn_count}, hubs={len(ws.hubs.hubs)}, trackers={list(ws.engine.trackers.keys())}, claims={len(ws.claims.claims)}")
            continue
        if line == "/hubs":
            novel = [cid for cid in ws.hubs.hubs if cid.startswith("novel_")]
            print(f"[hubs] total={len(ws.hubs.hubs)}, novel={novel}")
            continue
        if line == "/claims":
            for cl in ws.claims.claims[-10:]:
                print(f"  t{cl.turn_id}: ({cl.subject_actor}, {cl.target_concept_id}, {cl.predicate}, pol={cl.polarity}, scope={cl.time_scope})")
            continue

        reply, dec = ws.step(line)
        print(f"Mind [{dec.status}]> {reply}")


if __name__ == "__main__":
    main()
