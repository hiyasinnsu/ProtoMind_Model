# v7.2 次セッション引き継ぎメモ（2026-12-04 終了時点）

本メモは、次セッションが本ファイルのみを参照して即座に再開できるよう、現在の作業状態・重みフォルダ・評価結果・未解決課題・次候補をまとめたものである。

---

## 1. 現在の状態（2026-12-04 時点）

- **リポジトリ状態**: 全変更は **未コミット**（`PROTO_MIND/` 配下のみ変更。親ルート及び `JPN_LLM`/`CLAUDE_DTM`/`scratch`/ルート `project.md` は未変更）。
- **主要変更ファイル**:
  - コア・抽出器: [protomind_core.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/protomind_core.py), [unified_agent.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/unified_agent.py), [neural_extractor.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/neural_extractor.py), [concept_jepa.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/concept_jepa.py), [thought_lm.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/thought_lm.py)
  - 学習・統計・評価: [refit_lang_stats_v72.py](file:///f:/GLM_PROJECT/PROTO_MIND/scripts/refit_lang_stats_v72.py), [train_neural_extractor_v72.py](file:///f:/GLM_PROJECT/PROTO_MIND/scripts/train_neural_extractor_v72.py), [eval_holdout_internal_v72.py](file:///f:/GLM_PROJECT/PROTO_MIND/analysis/eval_holdout_internal_v72.py), [holdout_internal_v72.json](file:///f:/GLM_PROJECT/PROTO_MIND/analysis/holdout_internal_v72.json)
  - テスト: [conftest.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/conftest.py), [test_conceptual_loop.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/test_conceptual_loop.py), [test_v72_stage1_core_fixes.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/test_v72_stage1_core_fixes.py), [test_v72_stage2a_unsupervised_and_doc.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/test_v72_stage2a_unsupervised_and_doc.py), [test_v72_stage2b_neural_and_jepa.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/test_v72_stage2b_neural_and_jepa.py)
- **`isascii()` 回帰ガード**: `models/unified_agent.py == 40`, `models/protomind_core.py == 5`（増加なし）。
- **テスト状況**:
  - Stage 2B（`s2b`）完了時点では全 `pytest tests/` が **`301 passed, 0 failed`**（`430.39s`）。
  - 疑問符保持（`split_sentences_keep_punct`）反映後に `test_neural_extractor_and_jepa.py` + `test_v72_stage2b_neural_and_jepa.py` は **`11 passed`**。
  - **注意（未実施）**: `s2c` 重み生成後および Stage 2C 系 6 修正（`derive_inherited`, `bound_neg_units`, `?` 保持等）後の **全 301 件 `pytest tests/`** と **Stage 2C 専用ユニットテスト**、**`prod100` 日常会話広義スコア** は未実行。
- **各種カウンター**:
  - 封印判定（thinking gate v1）: **`0 / 5` 回**（`analysis/thinking_gate/{run_gate.py, criteria_v1.json, judge_v1.json}` 未改変、封印フォルダ未接触）。
  - 練習問題（段階 0 の 56 問）: Stage 1〜2 期間中 **`0` 回**。
  - 固定取り置き問題（`analysis/holdout_internal_v72.json`, 112 問）: **累計 `11` 回**使用（`runs/holdout_v72/` に 11 ファイル）。
  - `diverse_prose_v71.py`（24 問）: **累計 `6` 回**使用。
  - 予算: Colab `0 CU` 消費（残 `417.35 CU`）、API 本フェーズ追加 `\$0.00`（セッション累計 `\$0.0011`、上限 `\$30`）。

---

## 2. 重み・統計・評価フォルダ一覧

| 種別 | パス | 用途・状態 |
|---|---|---|
| 比較基準 (`v7.0 final`) | `PROTO_MIND/runs/stage6_pm_v7_0_final` | v7.0 最終重み。`holdout_internal_v72` `hybrid` で `31/112`（練習問題参考値: 発話 `48%`, ① `44/56` hybrid / `39/56` stat）。 |
| 自然文統計・中間チェックポイント (`s2a`) | `PROTO_MIND/runs/stage8_pm_v7_2_s2a` | 最新の `data_jpn_v2/lang_stats_v7_2.json`（`bound_neg_units` 導入・`does`/`得意`/`知って` 除去・`leak_hits=0`）を載せた 563M LM 親フォルダ。 |
| 統計正本 (`lang_stats_v7_2`) | `PROTO_MIND/data_jpn_v2/lang_stats_v7_2.json` | ゼロ漏洩監査済み（`lang_stats_v7_2_audit.json`, `leak_hits=0`）。`refit_lang_stats_v72.py` の最新出力。 |
| Stage 2B 重み (`s2b`) | `PROTO_MIND/runs/stage8_pm_v7_2_s2b` | `301/301` pytest 確認済み。JEPA 未見監査良好（`unseen_syn_cos=0.6831 > 0.5556`, `fpr85=0.0`）。ただし EN 疑問文マイニングが `0` 件だった旧データで学習（`hybrid 47/112`, `neural 23/112 [EN 2/56]`）。 |
| **最新重み (`s2c`)** | **`PROTO_MIND/runs/stage8_pm_v7_2_s2c`** | セッション終了時に学習・1回評価完了。SODA 対話展開＋`?`/`？` 保持により `ja_q=558, en_q=558, causal_tr=702`、`holdout_internal_v72 (hybrid)` **`50/112 (0.4464)`**。ただし `exclusive_unseen_fpr_at_085=0.1`、全 pytest・`neural` 単独評価・`diverse_prose` 未実施。 |
| 取り置き評価ログ一覧 | `PROTO_MIND/runs/holdout_v72/` | 上記 11 件の 112 問評価結果と 6 件の `diverse_prose` 評価結果を保存。 |

---

## 3. `holdout_internal_v72`（112 問）定量推移サマリー

| 版（モード） | ① 総合 (`112`) | JA (`56`) | EN (`56`) | `known` | `deriv` | `sub` | `unk` | `con` | `inq` | `hyp` |
|---|---|---|---|---|---|---|---|---|---|---|
| Stage 0: `v7.0 final` (`hybrid`) | `31/112 (0.2768)` | `15/56` | `16/56` | — | — | — | — | — | — | — |
| Stage 1: `v7.0` + Core是正 (`hybrid`) | `46/112 (0.4107)` | `24/56` | `22/56` | `6/16` | `5/16` | `4/16` | `16/16` | `1/16` | `12/16` | `2/16` |
| Stage 2A.2: 自然文 `lang_stats` (`hybrid`) | `46/112 (0.4107)` | `24/56` | `22/56` | `5/16` | `5/16` | `1/16` | `16/16` | `5/16` | `12/16` | `2/16` |
| Stage 2B: `s2b` (`hybrid`) | `47/112 (0.4196)` | `26/56` | `21/56` | `4/16` | `6/16` | `4/16` | `16/16` | `3/16` | `14/16` | `0/16` |
| Stage 2B: `s2b` (`neural` 単独) | `23/112 (0.2054)` | `21/56` | `2/56` | `1/16` | `0/16` | `4/16` | `9/16` | `1/16` | `8/16` | `0/16` |
| **最新 `s2c` (`hybrid`)** | **`50/112 (0.4464)`** | **`28/56`** | **`22/56`** | `3/16` | `6/16` | `6/16` | `16/16` | `4/16` | `15/16` | `0/16` |

- **`s2c` vs `Stage 2A.2 (46/112)` ペア比較**: `both_ok=37, only_new=13, only_base=9, both_bad=53, mcnemar_p=0.523467`（JA `28 vs 24, p=0.387695`, EN `22 vs 22, p=1.0`）。
- **`s2c` vs `v7.0 final (31/112)` ペア比較**: `both_ok=30, only_new=20, only_base=1, both_bad=61, mcnemar_p=0.000021`。

---

## 4. 未解決の課題（事実ベース）

1. **`hypothesis_vs_direct (0/16)`・`known_fact (3/16)`・`contradiction_detect (4/16)` が依然として主要ボトルネック**:
   - `contradiction_detect` では依然として JA `5/8`・EN `3/8` が `state=4 (ACCEPT)` として矛盾を受け入れ、EN で `state=0 (2/8)`・`state=2 (2/8)` が残っている（一方 `unknown_absent 16/16` と `active_inquiry 15/16` は高水準）。
   - `known_fact` が `5/16 (2A.2) → 3/16 (s2c)` に下がっており、`st=2 (UNKNOWN)` 落ちが日英とも残存（JA の生サンプルでも `known_fact` / `derived_inheritance` が `st=2` に落ちている）。
   - `unknown_absent` の JA 生応答に数値作話（「おおよそ 1.3 gです」）が残っており、`st=2` でも発話層（基準 ②/④）の課題がある。
2. **`s2c` 学習後の検証・監査ギャップ**:
   - `s2c` 反映後の全 `pytest tests/`（301 件超）および Stage 2C 修正項目の回帰テスト（`test_v72_stage2c_general_fixes.py`）が未作成・未実行。
   - `s2c` の `exclusive_unseen_fpr_at_085` が **`0.1`**（目標 `<= 0.05` を超過、ep=1..30 すべて `0.100~0.200`）。
   - `s2c` の `neural` 単独モード評価、`diverse_prose_v71`（24 問）、および `prod100` 日常会話広義スコア（Goal 終了条件 A の `>= 0.90`）が未計測。
3. **設計・運用上の制約・注意**:
   - `unified_agent.py` 内の空白区切り判定（Stage 2A 中間策）は未撤去。
   - `holdout_internal_v72.json` は既に **11 回**参照済みのため、個別失敗を見て合わせる過適合を避け、新しい一般テストや `diverse_prose`/別ドメイン検証と併用する必要がある。

---

## 5. 次の候補（3 案）

### 候補 1（最優先・堅実）: `s2c` の回帰検証と `neural` 単独・日常会話ベースライン確定
1. Stage 2C の 6 修正（`read_document` 例外、`bound_neg_units`、無読点 `実は`/`actually` 処理、サブワード不変 `derive_inherited`、`?` 保持 `extract_propositions_and_causal`、`hybrid` 疑問文保護）を検証する `tests/test_v72_stage2c_general_fixes.py` を追加し、`pytest tests/` 全件合格（0 failed）を確認する。
2. `s2c` で `eval_holdout_internal_v72.py --extractor-mode neural`（`?` 保持後の EN 2/56 回復確認）と `eval_diverse_prose_v71.py` および `prod100`（広義スコア `>= 0.90` 要件確認）を 1 回ずつ測る。
3. その上で `known_fact (3/16)`・`hypothesis_vs_direct (0/16)`・`contradiction_detect (4/16)` の原因を**ホールドアウトを見ずに一般的な合成文と `s2c` の `neural` 生出力トレース**で切り分ける。

### 候補 2（① の底上げ本命）: `known_fact` / `contradiction_detect` / `hypothesis_vs_direct` の構造改善（Stage 3 準備）
- `contradiction_detect` の `state=4 (ACCEPT)` 残存（特に長文・言い換え述語間での矛盾認識失敗）に対し、`ConceptJEPA` の `exclusive_unseen_fpr_at_085` 改善（`0.1 → <= 0.05`: 排他ハードネガティブ比率・`sym_pos` と反義語/排他語対比のバランス見直し）と、`NeuralWorkspaceExtractor` の因果・仮説表現（`rel_type == CAUSAL_POS`, 推論根拠区別）の学習・推論接続を見直す。
- `s2c` の `known_fact (3/16)` 低下が「`unified_agent.py` の `bound_neg_units` 導入」か「`wh_units` 縮小」か「`s2c` ニューラル抽出の上書き」かを、まず **`s2a2` コード vs 現コード（統計単独）** や合成対話で切り分ける（対照 A/B）。

### 候補 3（発話忠実度 ②・④ への接続準備）: ① 目標水準の見極めと案 2（発話制御）検討
- もし一般構造改善後も思考ゲート基準 ①（各種別 `>= 0.90`）に対して取り置きが `0.45〜0.55` 帯で頭打ちとなる場合、何が律速か（抽出器・言い換え照合・`IterativeConceptualLoop`・複数文の暗黙因果）の定量証拠を添えて利用者へ方針確認（Stage 3/案 2 との分担、思考状態 `0/1/2/3` と発話層 ② の接続強化）を相談する。

---

## 6. 次セッション再開時チェックリスト

1. `cd f:/GLM_PROJECT/PROTO_MIND` で `git status --short` により未コミット差分を確認（意図せぬファイル変更がないこと）。
2. `python -c "from pathlib import Path; print(Path('models/unified_agent.py').read_text(encoding='utf-8').count('isascii()'), Path('models/protomind_core.py').read_text(encoding='utf-8').count('isascii()'))"` で `40 5` を確認。
3. **厳守事項**: 原則 7（手動否定ラベル禁止）・原則 14（採点役判定の学習/選別利用禁止）・最大原則 1〜3（語種/定型パッチ禁止、日英一般性、配分設計）・封印判定フォルダ/ファイル不接触（現在 `0/5` 回）・`read_document`/`respond` へのログ出力禁止。
