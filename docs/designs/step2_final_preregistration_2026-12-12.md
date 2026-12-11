# Step 2 Final Pre-Registration & One-Shot Sealed Evaluation Protocol (2026-12-12)

> Pre-registered **before** running the single-shot honest evaluation of Step 2 (`small_world_val3.jsonl`, `meta_eval_v1.1 heldout`, `meta_eval_v1.1 alt`) following the Claude Opus 5.5 Reviewer audit (`CONDITIONAL GO`, `docs/principles.md` §8 Scene-3).

## 1. Single Pre-Registered Candidate (Strict Exclusion of Alternatives)
- **Candidate**: `ProtoMindLM (stage8_pm_v7_2_s2c)` + `ReadingExtractor v4v (ckpt_step_2770.pt)` + `AtomicMatcher m4i5 (τ=0.70)` + `SpeechRealizer SR3e` + `morph_paradigms.json` (pure greedy decoding, zero Python rescue patches).
- **Explicit Prohibition**: Do **NOT** evaluate `v4s_c3` or any second candidate on `small_world_val3.jsonl`, `meta_eval_v1.1 heldout`, or `meta_eval_v1.1 alt`.
- **Expected Honest Performance Note**: Excluding `sw_val2` (used for Step 2B-2 error tracing), `v4v@step2770` scored `289/410` vs `v4s_c3` `287/410` (`+2`: `dev 46/60`, `sw_train 59/104`, `sw_val 28/54`, `CMA_v75 156/192`), so the expected delta vs `v4s_c3` on unseen `small_world_val3` is near `0`.

## 2. Exact CLI Flags (All Explicit, Pure Greedy, No External LLM)
- **Common model flags**:
  - `--protomind-dir runs/stage8_pm_v7_2_s2c`
  - `--matcher runs/cross_matcher_v4_iter5/atomic_matcher.pt`
  - `--min-confidence 0.70`
  - `--mode hybrid`
  - `--reading-extractor runs/reading_extractor_v4v/ckpt_step_2770.pt`
  - `--morph-paradigms runs/morph/morph_paradigms.json`
  - `--speech-realizer runs/speech_realizer_v3e/speech_realizer.pt`
  - **Prohibited flags (must be OFF / omitted)**: `--beam-contradiction`, `--constrain-subject-span`, `--faithful-oracle-cache`
- **`eval_meta_v1.py`-specific explicit flags**:
  - `--backend protomind`
  - `--calibrator ""`
  - Unset `OPENCODE_API_KEY` before execution (`env.pop("OPENCODE_API_KEY", None)`).
  - Omit `--baseline-json` on sealed runs so zero case IDs appear on stdout.
- **`eval_small_world_meta.py`-specific flags**:
  - `--data data_jpn_v2/small_world_val3.jsonl`
  - Omit `--baseline-json` on the sealed run so zero case IDs appear on stdout (compare only aggregate `k/n` vs Stage 4.6A `23/80`).

## 3. Immutable Asset & Dataset SHA-256 Manifest
| Role | Path | SHA-256 (64-hex) |
|---|---|---|
| Base ProtoMindLM | `runs/stage8_pm_v7_2_s2c/model.pt` | `e23beff01469dfb5ba5cc2f485e4639027c2e675438a1083d4dd5c3003834557` |
| ThoughtBox Embedder | `runs/stage8_pm_v7_2_s2c/embedder.pt` | `e7cdae83ca479c11a037670f66ec406d6f1c3cddf1b867d3280336da37cc85c6` |
| Projector | `runs/stage8_pm_v7_2_s2c/projector.pt` | `76a4e5370bf1c340abd9db889f71c6754067de5c529877cb622bfe327eaa9d64` |
| Metacog Head | `runs/stage8_pm_v7_2_s2c/metacog.pt` | `562ee1fd31a7194bee84aafaa990edfac9f67754412b72db33fde96b0bf29e19` |
| Tokenizer | `runs/stage8_pm_v7_2_s2c/dynamic_unit_tokenizer.json` | `b4859ab86f78f4c263f47ea55679d91605f632804601279b0c5fb28e06a6effa` |
| ReadingExtractor | `runs/reading_extractor_v4v/ckpt_step_2770.pt` | `d179177d992b891fee05d42d43fe4565edcde89ba4d50ee167496f34acc12317` |
| AtomicMatcher | `runs/cross_matcher_v4_iter5/atomic_matcher.pt` | `454f57dc4f0dbce65426a8af2f85bcd53b577f2f5b7f47e8f17b023224007836` |
| SpeechRealizer | `runs/speech_realizer_v3e/speech_realizer.pt` | `a03f0ce9aff8d1dc1db0df3d6d1034abe2af708e6b1a737ed08e2eaaa2f1f17e` |
| Morph Paradigms | `runs/morph/morph_paradigms.json` | `6a51710d809ad8bdedf6fc22ec344820974a68ac6c7bbf7d3f75df9a962935d3` |
| Sealed SW Val3 (80q) | `data_jpn_v2/small_world_val3.jsonl` | `33a412f50146143ce94538132a248d8517a7b40df52512df5bc3f1e0d1c47282` |
| Sealed `meta_eval_v1.1` `heldout` (120q) | `analysis/meta_eval_v1.json` | `c826739f7869cf3b539964895ef372c048e7410b19d4dcae480d8d5047fb142d` |
| Sealed `meta_eval_v1.1` `alt` (60q) | `analysis/meta_eval_v1_alt.json` | `04d802be65866cad0d436c45d80ab9deb23c52a64df82793d6a0f4cb59314d7c` |

## 4. `dev >= 51/60` Pre-Open Gate Waiver Reason
- Original pre-open gate required `dev >= 51/60`; current candidate scores `46/60` E2E (`47/60` internal).
- **Reason for one-shot honest opening**: Per explicit user instruction for Step 2 closure (*"数点届かない箇所があっても Python パッチで 80% に粉飾せず、正直な実力で `small_world_val3` と本番評価を測定して現行 `/goal` に区切りをつける"*), after exhausting independent LoRA training across all 3 components (`9.91 CU` spent against the ~10 CU budget) and confirming that remaining failures require Step 3 structural migration (`models/conceptual_loop.py`), waiving `51/60` is strictly an honest measurement decision and does not raise scores.

## 5. Pass Criteria & Honest Reporting Commitment
- `overall_case_ok >= 0.80` (on `heldout` 120q)
- `composite_5axis >= 0.80`
- `|heldout - alt| <= 10.0 pt` AND `alt >= 0.70`
- `CMA_v75 >= 129/192` (already measured at **`156/192`**)
- **Commitment**: Record all results verbatim even if below `0.80` (no post-hoc patch, no `--rescore-json` except for a documented scorer bug, no second candidate on sealed splits).

## 6. Execution Hardware, Rehearsal Gate, & Sealed Storage Rules
- **Hardware**: Home PC only (`scripts/run_step2_final_eval.py`, sequential single-process runs, zero workplace PC usage).
- **Mandatory Rehearsal (`--mode rehearsal`)**: Must reproduce exact case-for-case `+0/-0` parity on `sw_val2` (`34/60`) and `dev` (`46/60`) before `--mode sealed` can run.
- **One-Shot & Sealing Policy**:
  - Outputs written strictly to gitignored `runs/sealed_results/`:
    - `runs/sealed_results/sw_val3_step2_final_v4v_m4i5_sr3e.json`
    - `runs/sealed_results/meta_eval_v1_heldout_step2_final_v4v_m4i5_sr3e.json`
    - `runs/sealed_results/meta_eval_v1_alt_step2_final_v4v_m4i5_sr3e.json`
  - **Row-sealing invariant**: Agents and auditors must NEVER open, inspect, diff, or print any per-case rows from `runs/sealed_results/` or the sealed input datasets. Report only aggregate metrics printed to stdout.
  - Because `meta_eval_v1.1` is measured aggregate-only at Step 2 closure (max 1 re-measurement allowed at Step 3 completion), Step 3 development must create a fresh unseen split (e.g., `sw_val4`).
