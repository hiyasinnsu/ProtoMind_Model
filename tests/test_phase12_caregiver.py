"""Unit tests for Caregiver Governance, Model Allowlist, Cost Cap & Error Separation."""

from __future__ import annotations

from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baby_mind.caregiver_env import (
    ALLOWED_OPENCODE_MODELS,
    MAX_CAREGIVER_COST_USD,
    CostLimitExceeded,
    OfflineCurriculumEnv,
    OpenCodeCaregiverEnv,
    validate_caregiver_model,
)


def test_caregiver_model_allowlist_blocks_deepseek_v4_pro() -> None:
    assert ALLOWED_OPENCODE_MODELS == frozenset({"deepseek-v4.1-flash"})
    assert validate_caregiver_model("deepseek-v4.1-flash") == "deepseek-v4.1-flash"

    with pytest.raises(ValueError):
        validate_caregiver_model("deepseek-v4-pro")
    with pytest.raises(ValueError):
        OpenCodeCaregiverEnv(model="deepseek-v4-pro")
    with pytest.raises(ValueError):
        OpenCodeCaregiverEnv(model="gpt-4o")


def test_caregiver_cost_cap_and_distinct_error_tracking() -> None:
    env = OpenCodeCaregiverEnv(model="deepseek-v4.1-flash", api_key="dummy_key")
    # Invalid JSON increments parse_error cleanly (distinct from api_error / length_truncation)
    t_parse = env._parse_caregiver_json("not json at all", speaker_id="mom")
    assert t_parse.error_type == "parse_error"
    assert env.stats.parse_error == 1 and env.stats.api_error == 0

    # Reaching MAX_CAREGIVER_COST_USD aborts cleanly before making any network call
    env.stats.list_cost_usd = MAX_CAREGIVER_COST_USD
    with pytest.raises(CostLimitExceeded):
        env.next_utterance("...", topic_hint="りんご", turn_index=1)

    # Offline curriculum replay preserves zero-prior turns cleanly
    off = OfflineCurriculumEnv([{"text": "りんごはあかい", "speaker_id": "mom", "pos_events": ["ev_00"]}])
    turns = list(off.iter_turns())
    assert len(turns) == 1 and turns[0].text == "りんごはあかい" and turns[0].pos_events == ["ev_00"]
