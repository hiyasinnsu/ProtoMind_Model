# Phase 9 設計書：n次元連想記憶空間・距離検索・活性拡散・System-2検算・純ニューラル日本語連想

## 1. 全体ロードマップ上の位置づけ（1 → 2 → 3 → 6 → 4 → 5）

| Phase | 対応課題 | 主機能 |
|---|---|---|
| Phase 5（完了） | 1. 条件の論理演算 ＋ 関係伝播 | 凍結 `g15` 上に微分可能複合条件木 `CondExpr` と純ニューラル言語統合 |
| Phase 6（完了） | 2. 自発的抽象化（自律チャンク発見・類推） | Wake-Sleep ループでマクロ・複合述語・リレースキーマを教師なしで自発発見 |
| Phase 7（完了） | 3. アルゴリズム的思考（分岐・ループ・計画） | `If/Else` 分岐・`While` 5–8 回長さ外挿・循環安全停止・6–8 手探索・純ニューラル制御言語 |
| Phase 8（完了） | 6. 能動的な確認・実験 | 明示バージョン空間 `V`・EIG 判別盤面合成・`CERTAIN/CONTRADICTORY` 即時判定・純ニューラル日本語 Q&A |
| **Phase 9（本フェーズ）** | **4. 長期記憶の座標空間・距離検索・連想** | **$\mathbb{R}^{96} = e_{\text{pre}} \oplus e_{\text{delta}} \oplus e_{\text{struct}}$ 分解座標記憶・$O(N)$ 無教師因果グラフ `W_chain` ＋ 活性拡散・System-2 検算・純ニューラル日本語連想検索** |
| Phase 10 | 5. 現実の複雑な状況の抽象化 | 知覚→グラフ変換（達成基準未達なら `ProtoMindV3` 刷新を検討） |

## 2. プロジェクト根幹ロジック・保護方針

以下の既存ファイル・データ・記録は一切変更しない（読み取り・凍結推論のみ）：
- `models/protomind_v2.py`、`env_graph/language.py`、`models/multistep_wm.py`、`models/program_language.py`、`models/compound_cond.py`、`models/compound_language.py`、`models/chunk_memory.py`、`models/algo_program.py`、`models/algo_planner.py`、`models/algo_language.py`、`models/version_space.py`、`models/active_inquiry.py`、`models/inquiry_language.py`
- `data_graph/full/*`、`data_graph/phase4..8/*`
- `F:\GLM_PROJECT\project.md`、`PROTO_MIND/project.md` §9〜§14

推論時の制約：
- `MemoryCoordEncoder`、`AssociativeMemorySpace`、活性拡散検索、System-2 検算、`JapaneseAssocEncoder` は **`rule_id` やスロット名の完全文字一致（`find_by_name`）を一切使用しない**。
- 正規表現・キーワード辞書・外部事前学習済み重みも使用禁止。

## 3. アーキテクチャ設計（`models/associative_memory.py` / `models/assoc_language.py`）

### 3.1 3部分空間座標エンコーダ `MemoryCoordEncoder`（$\mathbb{R}^{96}$）
`GraphPairDiffEncoder(d_model=128, n_heads=4, d_ff=256, n_layers=2, edge_rank=32)` により入出力盤面対 `(sx, sy, se, sm)` を符号化し、3 つの独立 L2 正規化射影ヘッドで協調表現を生成：
$$z_{\text{coord}}(x, y) = \big[\; e_{\text{pre}} \in \mathbb{R}^{32} \;\big|\; e_{\text{delta}} \in \mathbb{R}^{32} \;\big|\; e_{\text{struct}} \in \mathbb{R}^{32} \;\big] \in \mathbb{R}^{96}$$
- **`e_pre`（前提条件部分空間）**: 同じ起動条件家族 (`cond_fam`) で引き寄せ（`SupCon`）。
- **`e_delta`（状態変化部分空間）**: 同じ作用家族 (`act_fam`) で引き寄せ（`SupCon`）。
- **`e_struct`（構造種類部分空間）**: `atomic` / `compound` / `if_branch` を分離。
- 全体 `coord`: 同一規則 (`rule_uid`) の別盤面事例間でマルチビュー `InfoNCE`。

### 3.2 無教師連想記憶空間 `AssociativeMemorySpace` と $O(N)$ 因果連鎖グラフ `W_chain`
- **`insert_from_examples`**: `VersionSpaceEngine`（`rule_id` 非参照）で観測例 `(sx, sy)` から実行可能な `Hypothesis` を推論し（単一原子仮説が見つからないフォールバックでも Occam マージン `0.06` を設けて偽 `compound` 化を防止）、**16 枚の純ランダム基準盤面群 `probe_x` 上のロールアウト座標 `c_probe` と観測事例自身の座標 `c_obs` を各部分空間ごとに `0.5 * c_probe + 0.5 * c_obs` で対称ブレンド・L2 正規化**して $\mathbb{R}^{96}$ 座標を登録する（Changed-Node Pooling `[h_chg, summ]` を採用）。これにより通常規則の普遍幾何と同調したまま稀発ガード `IfBranch` / 複合規則の協調精度も保たれ、**未見 OOD 規則も学習済み重みの一切の再学習なしで動的挿入可能**。
- **`rebuild_associative_graph`**:
  - `W_sim (N, N)`: `e_pre` / `e_delta` / `coord` のコサイン類似度から上位近傍を接続。
  - **`W_chain (N, N)`（無教師・行動ベースの因果連鎖行列、`A -> B`）**:
    1. 各記憶 $i$ を基準盤面 `probe_x` 上でロールアウトした状態 $y_i$ に対し、凍結 `ProtoMindV2` の条件表現 `encode_phi_q` と `proc_c_bank` で各クラスタ $c$ の活性化変化 $\Delta m_i(c) = \mathbb{P}(c \text{ active on } y_i \wedge \neg c \text{ active on } x)$ を $O(N)$ 回の順伝播のみで算出。
    2. $y_i \neq x$ かつ記憶 $j$ の前提条件 $c_j$ を $i$ が新たに発火させる度合いから有向因果重み $W_{\text{chain}}[i, j]$ を自律構築する（`rule_id` 非参照）。
  - `W_hebb (N, N)`: 協調発火した記憶対への Hebbian 結合更新 (`record_coactivation`)。

### 3.3 活性拡散検索 & System-2 検算
1. **単一記憶検索 (`retrieve_and_verify_single`)**:
   $\mathbb{R}^{96}$ 距離上位 $K=10$ 候補を抽出し、支持例 `(sx, sy)` に対する厳密ロールアウト検算（離散セル不一致 `mm` と加重交差エントロピー `< tau_verify`）を通過した記憶のみ `VERIFIED` として採用。該当なし・矛盾時は `NO_MATCH` を返しハルシネーションを防ぐ。
2. **2 ホップ連鎖連想 (`retrieve_and_verify_chain`)**:
   - **OFF（1-hop 近傍）**: `coord` 全体距離上位 8 原子記憶の全組合せ 64 ペアのみを検証。
   - **ON（活性拡散）**: `q_pre` から起動側シード $s_A = \cos(q_{\text{pre}}, M_{\text{pre}})$、`q_delta` から終端側シード $s_B = \cos(q_{\text{delta}}, M_{\text{delta}})$ を計算し、`W_chain` に沿って双方向へ活性拡散：
     $$\text{act}_{A\to B} = \text{relu}(s_A) W_{\text{fwd}}, \qquad \text{act}_{B\to A} = \text{relu}(s_B) W_{\text{bwd}}^\top$$
     さらに属性チャネル分解キュー（変化属性数が 2 以上の場合の属性別 `coord`/`e_delta`）・$O(N)$ 無教師条件和集合 `IoU(c_A \cup c_B, chg_nodes)`・$O(M_a)$ ニューラル作用プロトタイプ整合 (`eval_action_probs`) を統合して上位 **64 ペア**（`0.29%` of $O(N^2)$）のみを抽出し、バッチ化 System-2 2段階ロールアウト $B(A(s_x))$（許容閾値 `mm <= max(4, K)`・`ce < max(tau_verify + 1.50, 2.0)`）で検算する。

### 3.4 純ニューラル日本語連想検索 (`env_graph/assoc_language.py`, `models/assoc_language.py`)
- **`JapaneseAssocEncoder`**: ゼロから学習する文字レベル Transformer が日本語記述・語順反転 OOD 表現・あいまい部分手がかり文を直接 $\mathbb{R}^{96}$ 座標へ写像し、名前一致ゼロで記憶空間を距離検索する（語彙 `vocab` は `train` 分割のみから構築し `<unk>` ゼロ）。
- **`query_fuzzy_with_system2`**: 条件だけ・行動だけの曖昧日本語キュー + 視覚盤面 1 例から、言語側 `cue_logits` に基づく相補的部分空間統合（言及側部分空間＝言語座標重視・非言及側＝1盤面視覚座標重視）で候補を抽出し、System-2 検算により統合スコアで正答規則を特定する。

## 4. 事前登録した成功・維持基準（3 シード平均 `s42 / s43 / s44`）
- **9A（n次元座標空間・距離検索、`N >= 140`）**:
  - 部分空間分離: `e_pre` (`same_cond - diff_cond`) `>= +0.45`、`e_delta` (`same_act - diff_act`) `>= +0.45`
  - ID 記憶検索 (`id_mem_test`, 120 ep): Top-5 recall `>= 0.92`、System-2 verified exact `>= 0.90`
  - 動的 OOD 挿入 (`ood_dynamic_test`, 90 ep、再学習なし): Top-5 recall `>= 0.85`、System-2 verified exact `>= 0.85`
- **9B（2ホップ因果連鎖上の活性拡散、`chain_assoc_test`, 120 ep）**:
  - 原子記憶のみ保持（複合マクロ `A;B` 非保持）、`<= 64` ペア検算予算（$O(N^2)$ の `< 10%`）
  - 活性拡散 ON exact acc `>= 0.85`、ON vs OFF（1-hop k-NN, 同 64 ペア予算）優位 **`>= +20pt`**
- **9C（System-2 ハルシネーション抑止、`absent_distractor_test`, 60 ep）**:
  - 未登録／矛盾クエリ拒否率 `absent_reject_rate >= 0.95`（偽陽性 `< 0.05`）
- **9D（純ニューラル日本語連想・文字一致ゼロ）**:
  - 未見 OOD 言い回し (`heldout`, `find_by_name == 0.0`): Top-5 `>= 0.85`、Top-1 `>= 0.70`
  - 曖昧部分日本語＋視覚 1 盤面 System-2 (`fuzzy_multimodal_test`): exact acc `>= 0.88`
  - `truncation_count == 0`、`<unk>` ゼロ
- **維持**: Peak VRAM `< 2.5 GB`、全既存 102 テスト＋新規 Phase 9 テスト全合格（`pytest -q` 単独実行）、保護ファイル未変更。

## 5. タスク一覧
- [x] Task 9-0: 詳細設計書 `docs/designs/phase9_associative_memory.md` 作成＋`project.md` §15 骨格登録
- [x] Task 9-1: `env_graph/assoc_world.py`・`tests/test_phase9_assoc_env.py`・`data_graph/phase9/` 生成
- [x] Task 9-2: `models/associative_memory.py`・`train_phase9_memory.py`（3 seed）・`tests/test_phase9_memory.py`
- [x] Task 9-3: `env_graph/assoc_language.py`・`models/assoc_language.py`・`train_phase9_lang.py`（3 seed）・`tests/test_phase9_lang.py`
- [x] Task 9-4: `evaluate_phase9_memory.py`（3 seed）・`outputs/phase9_memory_space.html`
- [x] Task 9-5: 全 `pytest -q` 単独回帰・保護ファイル検証・`project.md` §15 完了記録

## 6. 最終検証結果（3 シード `s42 / s43 / s44`, 2026-11-24）

### 6.1 3シード統合評価表（`runs/p9_memory_summary.json`, `ALL_GATES_PASS = True`, 16/16 ゲート合格）

| 指標 | ゲート基準 | Seed 42 | Seed 43 | Seed 44 | 3シード平均 | 判定 |
|---|---|---|---|---|---|---|
| `9A` `sep_pre` (`same - diff`) | `>= 0.45` | `0.8565` | `0.8533` | `0.8455` | **`0.8518`** | PASS |
| `9A` `sep_delta` (`same - diff`) | `>= 0.45` | `1.0039` | `0.9802` | `0.9866` | **`0.9902`** | PASS |
| `9A` `id_top5` (`id_mem_test`, 120 ep) | `>= 0.92` | `0.9917` | `0.9917` | `0.9917` | **`0.9917`** | PASS |
| `9A` `id_exact` (`id_mem_test`, 120 ep) | `>= 0.90` | `0.9542` | `0.9292` | `0.9479` | **`0.9438`** | PASS |
| `9A` `ood_dyn_top5` (44 未見 OOD, 再学習なし) | `>= 0.85` | `0.9222` | `0.8556` | `0.9111` | **`0.8963`** | PASS |
| `9A` `ood_dyn_exact` (90 ep, 再学習なし) | `>= 0.85` | `0.9028` | `0.8778` | `0.8944` | **`0.8917`** | PASS |
| `9B` `chain_on_exact` (`chain_assoc_test`, 120 ep) | `>= 0.85` | `0.9188` | `0.8938` | `0.9354` | **`0.9160`** | PASS |
| `9B` `chain_off_exact` (1-hop k-NN, 同64ペア) | — | `0.2167` | `0.2375` | `0.2146` | **`0.2229`** | — |
| `9B` `chain_on_vs_off_gain` | `>= +0.20` | `+0.7021` | `+0.6563` | `+0.7208` | **`+0.6931`** | PASS |
| `9B` `chain_pair_ratio` (`64 / N_a(N_a-1)`) | `< 0.10` | `0.0029` | `0.0029` | `0.0029` | **`0.0029`** | PASS |
| `9C` `absent_reject_rate` (60 ep) | `>= 0.95` | `1.0000` | `1.0000` | `1.0000` | **`1.0000`** | PASS |
| `9D` `lang_ood_top5` (構成的 held-out 852文) | `>= 0.85` | `0.9777` | `0.9577` | `0.9636` | **`0.9664`** | PASS |
| `9D` `lang_ood_top1` | `>= 0.70` | `0.8920` | `0.8427` | `0.8298` | **`0.8549`** | PASS |
| `9D` `lang_fuzzy_exact` (曖昧日本語 + 1視覚盤面) | `>= 0.88` | `0.9141` | `0.8712` | `0.8939` | **`0.8931`** | PASS |
| `9D` `name_match_rate` / `truncation_count` | `== 0.0` / `== 0` | `0.0` / `0` | `0.0` / `0` | `0.0` / `0` | **`0.0` / `0`** | PASS |
| 維持: Peak VRAM | `< 2.5 GB` | `0.089` | `0.090` | `0.090` | **`0.090 GB`** | PASS |

### 6.2 全回帰テスト・保護ファイル確認
- `python -X utf8 -m pytest -q`（GPU 単独実行）: **`108 passed, 3 warnings in 231.77s`**（既存 102 件 + Phase 9 新規 6 件、全合格・スキップなし）。
- 保護対象 13 ファイル + `F:\GLM_PROJECT\project.md` + `PROTO_MIND/project.md` §9〜§14 の最終更新時刻・内容が未変更であることを確認済み。
- 生成済みの可視化レポート: `outputs/phase9_memory_space.html`（最小プレーン HTML + 2D PCA SVG + 代表トレース）。
