"""Unified Conversational Cognitive System (`ConceptMindWorkspace`) for Phase 11."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from concept_mind.calibrate_and_eval_core import DATA_DIR
from concept_mind.claim_store import ClaimStore
from concept_mind.concept_space import ConceptHubSpace
from concept_mind.language_codec import (
    InhibitoryVerifier,
    LanguageCodec,
    MockLanguageCodec,
    deterministic_mouth_render,
)
from concept_mind.lexicon import LexiconRegisterLayer, build_seed_lexicon
from concept_mind.metacog_engine import CognitiveDecision, MetacogConfig, MetacogSchemaEngine
from concept_mind.mock_parser_spec import ExtractedUtterance
from concept_mind.seed_concepts import build_seed_concept_space


def load_calibrated_config(path: Path | None = None) -> MetacogConfig:
    p = path or (Path(__file__).resolve().parent.parent / "runs" / "p11_calibrated_config.json")
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        valid = {k: raw[k] for k in MetacogConfig.__dataclass_fields__ if k in raw}
        return MetacogConfig(**valid)
    return MetacogConfig()


@dataclass
class WorkspaceTurnRecord:
    turn_id: int
    user_text: str
    extracted: dict[str, Any]
    status: str
    target_concepts: list[str]
    selected_surfaces: list[str]
    reply: str
    verifier_passed_first: bool = True


class ConceptMindWorkspace:
    """Integrates Non-Verbal Conceptual Core with LanguageCodec Ear/Mouth & InhibitoryVerifier."""

    def __init__(
        self,
        codec: LanguageCodec | None = None,
        config: MetacogConfig | None = None,
        verifier: InhibitoryVerifier | None = None,
    ) -> None:
        self.codec: LanguageCodec = codec if codec is not None else MockLanguageCodec()
        self.config: MetacogConfig = config if config is not None else load_calibrated_config()
        self.verifier: InhibitoryVerifier = verifier if verifier is not None else InhibitoryVerifier()
        self.hubs: ConceptHubSpace = build_seed_concept_space()
        self.lex: LexiconRegisterLayer = build_seed_lexicon()
        self.claims: ClaimStore = ClaimStore()
        self.engine: MetacogSchemaEngine = MetacogSchemaEngine(
            self.hubs, self.lex, claim_store=self.claims, config=self.config
        )
        self.turn_count: int = 0
        self.history: list[WorkspaceTurnRecord] = []

    def reset_episode(self) -> None:
        """Reset conversational state back to seed concepts/lexicon without memory bleed."""
        self.hubs = build_seed_concept_space()
        self.lex = build_seed_lexicon()
        self.claims = ClaimStore()
        self.engine = MetacogSchemaEngine(
            self.hubs, self.lex, claim_store=self.claims, config=self.config
        )
        self.turn_count = 0
        self.history = []

    def _prioritize_mentions(self, text: str, ext: ExtractedUtterance) -> list[str]:
        """Ensure quoted/unknown target terms aren't shadowed by comparison foils (e.g., '電車と違って')."""
        mentions = list(ext.mentions)
        known = self.lex.all_known_surfaces()
        # Pick up Japanese corner-bracketed tokens 「...」 missing from Ear output (skip raw JSON mock inputs)
        if not text.lstrip().startswith("{"):
            quoted = re.findall(r"「([ぁ-んァ-ン一-龥a-zA-Z0-9_]+)」", text)
            for q in quoted:
                if q not in mentions and (q in self.engine.trackers or q not in known):
                    mentions.insert(0, q)
        if ext.intent != "ANALOGY" and len(mentions) > 1:
            # Prefer unknown/tracked target term first if another mention is a comparison foil
            tracked_or_unk = [m for m in mentions if m in self.engine.trackers or m not in known]
            if tracked_or_unk and mentions[0] not in tracked_or_unk:
                first_unk = tracked_or_unk[0]
                mentions = [first_unk] + [m for m in mentions if m != first_unk]
        return mentions

    def step(self, user_text: str) -> tuple[str, CognitiveDecision]:
        self.turn_count += 1
        known = self.lex.all_known_surfaces()
        ext, _ = self.codec.parse_ear(user_text, known_surfaces=known)

        # Fast path for social chat / smalltalk without heavy graph/schema passes
        if ext.intent == "FAST_CHAT":
            dec = CognitiveDecision(status="FAST_CHAT")
            raw_reply, _ = self.codec.render_mouth(dec, user_text)
            reply, verified_first = self.verifier.verify_or_repair(self.codec, dec, user_text, raw_reply)
            self.history.append(
                WorkspaceTurnRecord(
                    turn_id=self.turn_count,
                    user_text=user_text,
                    extracted=ext.__dict__,
                    status=dec.status,
                    target_concepts=[],
                    selected_surfaces=[],
                    reply=reply,
                    verifier_passed_first=verified_first,
                )
            )
            return reply, dec

        mentions = self._prioritize_mentions(user_text, ext)
        dec = self.engine.process_structured_utterance(
            turn_id=self.turn_count,
            intent=ext.intent,
            mentions=mentions,
            subject_actor=ext.subject_actor,
            predicate=ext.predicate,
            polarity=ext.polarity,
            time_scope=ext.time_scope,
            certainty=ext.certainty,
            obs_feats=ext.observed_features,
            context_register=ext.context_register,
            goal_requires_disambig=ext.goal_requires_disambig,
            user_prev_surface=mentions[0] if mentions else None,
        )

        raw_reply, _ = self.codec.render_mouth(dec, user_text)
        reply, verified_first = self.verifier.verify_or_repair(self.codec, dec, user_text, raw_reply)
        self.history.append(
            WorkspaceTurnRecord(
                turn_id=self.turn_count,
                user_text=user_text,
                extracted={
                    "intent": ext.intent,
                    "mentions": mentions,
                    "subject_actor": ext.subject_actor,
                    "predicate": ext.predicate,
                    "polarity": ext.polarity,
                    "time_scope": ext.time_scope,
                    "observed_features": ext.observed_features,
                },
                status=dec.status,
                target_concepts=list(dec.target_concepts),
                selected_surfaces=list(dec.selected_surfaces),
                reply=reply,
                verifier_passed_first=verified_first,
            )
        )
        return reply, dec

    def save_state(self, path: Path) -> None:
        payload = {
            "turn_count": self.turn_count,
            "num_hubs": len(self.hubs.hubs),
            "novel_hubs": [
                {
                    "concept_id": cid,
                    "display_label": h.display_label,
                }
                for cid, h in self.hubs.hubs.items()
                if cid.startswith("novel_")
            ],
            "history": [
                {
                    "turn_id": h.turn_id,
                    "user_text": h.user_text,
                    "status": h.status,
                    "target_concepts": h.target_concepts,
                    "selected_surfaces": h.selected_surfaces,
                    "reply": h.reply,
                }
                for h in self.history
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
