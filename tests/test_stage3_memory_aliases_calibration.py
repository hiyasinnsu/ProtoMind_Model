"""CPU-only unit tests for Stage 3: surprise-gated promotion, alias unification, and calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import (  # noqa: E402
    LAYER_EPISODIC,
    LAYER_KNOWLEDGE,
    STATE_KNOWN,
    ClaimRecord,
    ProtoMindCore,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402


def test_surprise_gated_promotion_and_serialization(tmp_path: Path) -> None:
    core = ProtoMindCore(init_transition=False)
    c_low = core.registry.get_or_create_concept("weather")
    e_low = core.registry.get_or_create_element("mild")
    c_hi = core.registry.get_or_create_concept("neutron star")
    e_hi = core.registry.get_or_create_element("dense")

    for t in (1, 2):
        core.ltm.add_verified_claim(ClaimRecord(
            entity_id=c_low, element_id=e_low, polarity=1, speaker_id=0, turn_id=t,
            doc_id="chat", raw_text="Weather is mild.", memory_layer=LAYER_EPISODIC, surprise_score=0.4,
        ))
        core.ltm.add_verified_claim(ClaimRecord(
            entity_id=c_hi, element_id=e_hi, polarity=1, speaker_id=0, turn_id=t,
            doc_id="chat", raw_text="Neutron stars are dense.", memory_layer=LAYER_EPISODIC, surprise_score=2.8,
        ))

    res = core.consolidate_memory(min_confirmations=2, min_surprise=1.5)
    assert res["promoted_knowledge"] == 2
    assert core.ltm.layer_counts() == {"personality": 0, "knowledge": 2, "episodic": 2}

    core.save(tmp_path / "core")
    loaded = ProtoMindCore.load(tmp_path / "core")
    assert loaded.ltm.layer_counts() == {"personality": 0, "knowledge": 2, "episodic": 2}
    hi_claims = loaded.ltm.claims[(c_hi, e_hi)]
    assert any(abs(c.surprise_score - 2.8) < 1e-4 for c in hi_claims)


def test_multilingual_alias_unification_and_calibration() -> None:
    core = ProtoMindCore(init_transition=False)
    c_apple = core.registry.get_or_create_concept("apple")
    c_ringo = core.registry.get_or_create_concept("りんご")
    e_crisp = core.registry.get_or_create_element("crisp")
    core.ltm.add_verified_claim(ClaimRecord(
        entity_id=c_apple, element_id=e_crisp, polarity=1, doc_id="doc_en", memory_layer=LAYER_KNOWLEDGE
    ))
    core.ltm.add_verified_claim(ClaimRecord(
        entity_id=c_ringo, element_id=core.registry.get_or_create_element("red"), polarity=1, doc_id="doc_ja", memory_layer=LAYER_KNOWLEDGE
    ))

    # Simulated language-aligned JEPA vectors without any hardcoded rule in registry
    vec_map = {
        "apple": torch.tensor([1.0, 0.0, 0.0]),
        "りんご": torch.tensor([0.99, 0.14, 0.0]),
    }
    merged = core.registry.auto_unify_aliases(core.ltm, lambda s: vec_map[s], threshold=0.90)
    assert len(merged) == 1
    assert core.registry.surface_to_concept["apple"] == core.registry.surface_to_concept["りんご"]

    unified_cid = core.registry.surface_to_concept["りんご"]
    pol, _ = core.ltm.belief_state(unified_cid, e_crisp)
    assert pol == 1 and STATE_KNOWN == 0

    mc = MetacognitiveController(d_model=64)
    p_mid = mc.calibrate_confidence(0.8)
    assert 0.79 < p_mid < 0.81
    with torch.no_grad():
        mc.conf_bias.fill_(-1.0)
    assert mc.calibrate_confidence(0.8) < p_mid


def test_legacy_metacog_loads_strict_false(tmp_path: Path) -> None:
    d = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not d.exists():
        d = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(d / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(d / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    chat = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(init_transition=False), GrowingUnitTree(), stats, device=torch.device("cpu"), metacog=mc)
    chat.save(tmp_path / "m")
    # Simulate a legacy checkpoint missing conf_temperature / conf_bias
    sd = torch.load(tmp_path / "m" / "metacog.pt", map_location="cpu", weights_only=True)
    sd.pop("conf_temperature", None)
    sd.pop("conf_bias", None)
    torch.save(sd, tmp_path / "m" / "metacog.pt")
    loaded = UnifiedProtoMindChat.load(tmp_path / "m", device=torch.device("cpu"))
    assert abs(float(loaded.metacog.conf_temperature.item()) - 1.0) < 1e-6


def test_chat_online_rl_v7_artifacts_registered() -> None:
    import scripts.chat_online_rl as chat_online_rl

    for fname in (
        "neural_extractor.pt",
        "neural_extractor_config.json",
        "concept_jepa.pt",
        "concept_jepa_config.json",
    ):
        assert fname in chat_online_rl.BASE_ARTIFACT_FILES


def test_stage3_apple_ringo_unseen_and_decoupled_calibration() -> None:
    import inspect
    from scripts import run_stage3_memory_and_aliases as s3

    train_set = set(s3.BILINGUAL_CONCEPT_PAIRS_TRAIN)
    assert ("りんご", "apple") not in train_set
    assert ("りんご", "apples") not in train_set
    assert ("りんご", "apple") in set(s3.UNSEEN_ALIAS_POS_PAIRS)
    assert len(s3.UNSEEN_ALIAS_POS_PAIRS) >= 6 and len(s3.UNSEEN_ALIAS_NEG_PAIRS) >= 6
    src = inspect.getsource(s3)
    assert "score_surface_response" not in src
