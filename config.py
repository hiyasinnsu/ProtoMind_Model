"""Shared configurations for PROTO_MIND Phase 1."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    grid_size: int = 5
    num_colors: int = 6       # 1..6 (0 is empty)
    num_shapes: int = 4       # 1..4 (0 is empty)
    num_sizes: int = 2        # 1..2 (0 is empty)
    num_examples: int = 3
    num_candidates: int = 4
    min_objects: int = 3
    max_objects: int = 6

    # Dataset split sizes for full experiment
    train_size: int = 8000
    val_id_size: int = 1000
    test_id_size: int = 1000
    test_comp_ood_size: int = 800
    test_rule_ood_size: int = 500


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 128
    n_heads: int = 4
    dropout: float = 0.0

    # Baseline Transformer parameters (tuned to match ProtoMindV1 within +-10%)
    baseline_layers: int = 8
    baseline_d_ff: int = 384

    # ProtoMindV1 parameters
    num_fact_slots: int = 8
    num_hyp_slots: int = 3
    num_thinking_steps: int = 3
    grad_steps: int = 2
    predictor_layers: int = 2
    predictor_d_ff: int = 256
    relational_layers: int = 2
    relational_d_ff: int = 256
    verify_temp: float = 0.5


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 64
    epochs: int = 15
    lr: float = 6e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    change_weight: float = 8.0
    div_weight: float = 0.05
    verify_weight: float = 1.0
    meta_weight: float = 1.0
    query_weight: float = 1.5
    jsd_margin: float = 0.45
    jsd_margin_weight: float = 0.50
    jsd_solv_weight: float = 0.10
    num_workers: int = 0
    eval_steps: tuple[int, ...] = (1, 2, 3, 5, 7)


@dataclass(frozen=True)
class ModelConfigV15:
    d_model: int = 128
    n_heads: int = 4
    dropout: float = 0.0

    # BaselineRelTransformer parameters (7 layers = 2,103,526 vs ProtoMindV15 2,065,202, diff 1.82%)
    baseline_rel_layers: int = 7
    baseline_rel_d_ff: int = 384

    # ProtoMindV15 parameters
    num_fact_slots: int = 8
    num_hyp_slots: int = 3
    num_thinking_steps: int = 3
    train_steps_choices: tuple[int, ...] = (2, 3, 4)
    grad_steps: int = 2
    relational_layers: int = 2
    relational_d_ff: int = 256
    predictor_d_ff: int = 256
    edge_rank: int = 32
    verify_temp: float = 0.5
    verify_temp_pred: float = 0.35


@dataclass(frozen=True)
class TrainConfigV15:
    batch_size: int = 32
    epochs: int = 15
    lr: float = 6e-4
    weight_decay: float = 1e-2
    grad_clip: float = 3.0
    warmup_epochs: int = 1
    epoch_cooldown_sec: float = 1.5
    change_weight: float = 6.0
    unchg_obj_weight: float = 1.5
    div_weight: float = 0.05
    verify_weight: float = 1.0
    meta_weight: float = 1.0
    query_weight: float = 1.5
    jsd_margin: float = 0.45
    jsd_margin_weight: float = 0.50
    jsd_solv_weight: float = 0.10
    num_workers: int = 0
    eval_steps: tuple[int, ...] = (1, 2, 3, 5, 7)


@dataclass
class GraphEnvConfig:
    """Configuration for Phase 2 non-grid ConceptWorld."""

    min_entities: int = 4
    max_entities: int = 8
    num_attrs: int = 4
    attr_card: int = 4
    num_edge_types: int = 5
    support_k: int = 3
    session_len: int = 5


@dataclass
class ModelConfigV2:
    """Configuration for Phase 2 pure-relational models (`BaselineGraphTransformer` / `ProtoMindV2`)."""

    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 256
    edge_rank: int = 32
    dropout: float = 0.0
    enc_layers: int = 3
    pred_layers: int = 3
    err_layers: int = 2
    baseline_graph_layers: int = 4
    num_fact_slots: int = 8
    num_hyp_slots: int = 3
    slot_iters: int = 3
    n_think_steps: int = 3
    verify_tau: float = 0.5
    verify_temp_pred: float = 0.15
    max_mem_slots: int = 8
    write_err_guard: float = 0.85
    lora_rank: int = 8
    lora_alpha: float = 16.0
    sum_agg: bool | str = False  # Gate #10: GIN-style edge SUM aggregation (both models); "deg" = + per-type degree feats (Gate #11), "deg_post" = same, applied after attention, "res" = plain + reserved degree channel (Gate #12)
    edge_aux: bool | str = False  # Gate #14: edge-type reconstruction head (both models); "graph" = + node attrs (Gate #15)
    noise_attr: bool = False  # Gate #17: explicit per-node noise attribution in verification (+1 re-induction)
    noise_lambda: float = 2.0  # Gate #17: fixed cost of attributing one node to noise (set a priori, not tuned on test)
    noise_tau: float = 0.5
    noise_reinduce: bool | str = True  # Gate #17: re-induce once after setting aside noise; "select" = keep only if it fits better (#17c)
    noise_reinduce_at: str = "first"  # Gate #17: "first" = after the 1st verification; "last" = after the refinement loop (#17d)
    noise_meta: bool = False  # Gate #18: noise-mass features (sum, fraction of pairs) for the meta head
    noise_budget: float | None = None  # Gate #17b: max noise mass per support pair (sparsity prior); None = off
    induct_pool: str = "mean"  # "mean" (Gate #7/#8) | "minmax" (Gate #9 set-intersection condition pooling)


@dataclass
class TrainConfigV2:
    """Training configuration for Phase 2 (`episode` Stage A & `session` Stage B), GTX 1660 SUPER safe."""

    stage: str = "episode"  # "episode" | "session"
    batch_size_ep: int = 32
    batch_size_sess: int = 16
    epochs_ep: int = 20
    epochs_sess: int = 12
    lr_ep: float = 8e-4
    lr_sess: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 3.0
    warmup_epochs: int = 1
    epoch_cooldown_sec: float = 1.5
    change_weight: float = 2.0
    unchg_weight: float = 1.0
    div_weight: float = 0.05
    verify_weight: float = 1.0
    meta_weight: float = 1.0
    query_weight: float = 1.5
    write_gate_weight: float = 0.50
    read_gate_weight: float = 0.50  # Stage B read-gate self-supervision (0 = original Stage B)
    jsd_margin: float = 0.40
    jsd_margin_weight: float = 0.50
    jsd_solv_weight: float = 0.15
    jsd_warmup_epochs: int = 2
    sess_accum_steps: int = 2  # Stage B gradient accumulation (VRAM < 1.0 GB): micro-batches per step (g15 and earlier: 1)
    edge_aux_weight: float = 0.5  # Gate #14: weight of the edge-type reconstruction loss (if model has the head)
    induct_warmup_epochs: int = 8  # Gate #6/#7: SOLVABLE-only induction/execution warmup (both models)
    sess_eval_steps: int = 2
    eval_steps: tuple[int, ...] = (1, 2, 3, 5)

