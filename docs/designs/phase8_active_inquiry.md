# Phase 8 設計書：能動的な確認・実験（明示バージョン空間・情報利得 EIG 判別盤面合成・メタ認知的質問停止・純ニューラル日本語 Q&A）

## 1. 全体ロードマップ上の位置づけ（1 → 2 → 3 → 6 → 4 → 5）

| Phase | 対応課題 | 主機能 |
|---|---|---|
| Phase 5（完了） | 1. 条件の AND/AND-NOT/OR/NOR/NAND/XOR ＋ 関係伝播 | 凍結 `g15` 上に微分可能複合条件木 `CondExpr` と純ニューラル言語統合を構築 |
| Phase 6（完了） | 2. 自発的抽象化（自律チャンク発見・構造的類推） | Wake-Sleep ループで `8/8` マクロ・`8/8` 複合述語・リレースキーマを教師なしで自発発見 |
| Phase 7（完了） | 3. アルゴリズム的思考（分岐・ループ・計画） | `If/Else` 分岐・`While` 5–8 回長さ外挿・循環安全停止・6–8 手探索・純ニューラル制御言語 |
| **Phase 8（本フェーズ）** | **6. 能動的な確認・実験** | **明示バージョン空間 `V`・期待情報利得 EIG による判別実験盤面の自律合成・`CERTAIN`/`CONTRADICTORY` 早期停止・純ニューラル日本語標的質問 Q&A** |
| Phase 9 | 4. n 次元記憶空間での連想検索 | `[e_pre, e_delta, e_struct]` 距離検索＋活性拡散＋System-2 検算 |
| Phase 10 | 5. 現実の複雑な状況の抽象化 | 知覚→グラフ変換（達成基準未達なら `ProtoMindV3` 刷新を検討） |

## 2. プロジェクトの根幹ロジック・保護ファイル維持方針

以下の既存ファイル・データ・記録は一切変更しない（読み取り・凍結推論のみ）：
- `models/protomind_v2.py`、`env_graph/language.py`、`models/multistep_wm.py`、`models/program_language.py`、`models/compound_cond.py`、`models/compound_language.py`、`models/chunk_memory.py`、`models/algo_program.py`、`models/algo_planner.py`、`models/algo_language.py`
- `data_graph/full/*`、`data_graph/phase4..7/*`
- `F:\GLM_PROJECT\project.md`、`PROTO_MIND/project.md` §9〜§13

また、`VersionSpaceEngine`、`ActiveExperimentSynthesizer`、`InquiryValueNet`、`ActiveInquiryAgent`、および `AnswerUpdateNet` の推論段階では、**教師ルール番号 `rule_id` やオラクル内部メタデータ `ep_meta` を一切参照しない**（対話できるのは黒箱オラクル関数 `oracle_fn(x, edges, mask) -> y` または日本語応答文のみ）。正規表現・辞書マッチ・外部事前学習済み重みも使用禁止。

## 3. アーキテクチャ設計

### 3.1 明示バージョン空間 `V` と 3 値認識状態（`models/version_space.py`）
1. **仮説表現 `Hypothesis`**:
   - Phase 5A の無教師手続き記憶（`runs/p5_cond_v2_s{seed}/best.pt` の `proc_c_bank` / `proc_a_bank`）と凍結 `ProtoMindV2` を用い、入力事例群 `(sx, sy)` と一致する **複数の競争仮説集合 `V`** を明示的に保持する（`"atomic"`・`"compound"` (`CondExpr`)・`"if_branch"` (`BoardGuard` + then/else)）。
   - 多様な機能検証プローブ盤面群（`count==0, count==1, count>=2, FORALL` を含む 16〜24 盤面）上の出力一致率により、数値近傍クラスタの擬似重複のみを排除しつつ `EXISTS` / `COUNT_GE2` / `FORALL` 等の本質的な機能差は保持する。
2. **認識状態分類**:
   - `CERTAIN`: 機能重複除去後の生存仮説が唯一（`|V| == 1`）
   - `AMBIGUOUS`: 2 つ以上の機能的に異なる仮説が支持例で一致（`|V| >= 2`）
   - `CONTRADICTORY`: 一致仮説なし（`|V| == 0`）または検証誤差 `best_err >= tau_contra`
3. **期待情報利得（Expected Information Gain）**:
   - 候補実験盤面 `x_c` ごとに生存仮説 `h_i ∈ V` の予測出力盤面を一括ロールアウトし、同値クラスの大きさ分布 `n_g` から情報エントロピーを算出：
     $$\mathrm{EIG}(x_c; V) = -\sum_g \frac{n_g}{|V|} \log_2 \frac{n_g}{|V|}$$

### 3.2 能動実験合成器と価値ネットワーク（`models/active_inquiry.py`）
- **`InquiryValueNet`**: `GraphPairDiffEncoder`（支持対 `(sx, sy)` 符号化）＋ `GraphEncoder`（候補盤面符号化）により、認識状態ロジット（`CERTAIN / AMBIGUOUS / CONTRADICTORY`）と候補盤面 EIG 予測値を推定し、初期探索プールをランキング。
- **`ActiveExperimentSynthesizer`**: ランダム／均一属性／疎密シード盤面 32 枚から上位を選び、3 ラウンドの離散グラフ進化探索（ノード属性変異・辺追加削除・全ノード一様設定）で全生存仮説を最も強く分離する判別盤面 `x*` を自律合成（`max_eig >= log2(|V|)` 到達で即時完了）。
- **`ActiveInquiryAgent`**: `CERTAIN` と `CONTRADICTORY` には質問予算を 0 回しか使わず、`AMBIGUOUS` のみ最大 `budget <= 2` 回の判別実験を実行し、オラクル観測で `V` を順次絞り込む（`|V| == 1` 到達で早期停止）。

### 3.3 純ニューラル標的質問 Q&A（`env_graph/inquiry_language.py` / `models/inquiry_language.py`）
- 合成した判別盤面上の仮説不一致を日本語の「はい／いいえ」標的質問として提示。
- **`AnswerUpdateNet`**: 事前学習済み重み・正規表現・辞書一切なしの文字レベル Transformer が純日本語応答を `(AFFIRM=0, DENY=1, UNCERTAIN=2)` へ分類し、`AFFIRM` なら予測一致仮説を維持、`DENY` なら除外、`UNCERTAIN` なら誤削除せず不確定状態を維持して `V` を更新する。

## 4. 事前登録した成功基準・維持基準（3 シード平均 `s42 / s43 / s44`）

- **8A（未定 原子・複合論理ルール `ambig_atomic_compound`）**:
  - 能動実験後正答率（`budget <= 2`）: `>= 0.88`（受動 0 回質問比 `+35pt` 以上）
  - `B = 1` 時点でのランダム実験盤面比 EIG 合成優位: `>= +12pt`
- **8B（未定 `IfBranch` 分岐ガード `ambig_branch_guard`）**:
  - 能動実験後正答率（`budget <= 2`）: `>= 0.85`
  - `B = 1` 時点でのランダム実験盤面比 EIG 合成優位: `>= +20pt`、かつ合成盤面の平均 EIG `> 1.5x` ランダム盤面
- **8C（認識論的メタ認知・無駄質問ゼロ／矛盾拒否）**:
  - 既確定エピソードでの質問停止率 `certain_stop_rate >= 0.95`（かつ `certain_exact >= 0.90`）
  - 矛盾エピソード拒否率 `contra_reject >= 0.92`（`status == "CONTRADICTORY"`・無駄実験 0 回）
- **8D（純ニューラル標的日本語 Q&A）**:
  - 日本語 Q&A 後正答率 `lang_qa_post_acc >= 0.85`（質問前比 `+30pt` 以上）
  - 未見構文結合 OOD 応答理解 `lang_qa_answer_ood >= 0.90`（`truncation_count == 0`）
- **維持基準**:
  - Peak VRAM `< 2.5 GB`、既存テスト **95 件** ＋ Phase 8 新規テスト全合格（`0 failed`）、保護対象ファイル未変更。

## 5. タスク一覧
- [x] Task 8-0: 詳細設計書 `docs/designs/phase8_active_inquiry.md` 作成＋`project.md` §14 骨格登録
- [x] Task 8-1: `env_graph/inquiry_world.py`・`tests/test_phase8_inquiry_env.py`・`data_graph/phase8/` 生成
- [x] Task 8-2: `models/version_space.py`・`tests/test_phase8_version_space.py`
- [x] Task 8-3: `models/active_inquiry.py`・`train_phase8_inquiry.py`（3 seed）・`tests/test_phase8_inquiry.py`
- [x] Task 8-4: `env_graph/inquiry_language.py`・`models/inquiry_language.py`・`train_phase8_qa.py`（3 seed）・`tests/test_phase8_qa.py`
- [x] Task 8-5: `evaluate_phase8_inquiry.py`（3 seed）・`outputs/phase8_inquiry_trace.html`・全 `pytest -q` 単独回帰・`project.md` §14 完了記録

## 6. 3 シード検証結果（`s42 / s43 / s44` 平均、`runs/p8_inquiry_summary.json`）

| 指標群 | 測定項目 | 3シード平均 | 個別 (`s42 / s43 / s44`) | 事前基準 | 判定 |
|---|---|---:|---|---|---|
| **8A 原子・複合** | `eig_b2_acc`（`B<=2`） | **0.9813** | 0.990 / 0.983 / 0.971 | `>= 0.88` | PASS |
| 8A | `passive_acc` (`B=0`) | 0.4660 | 0.446 / 0.500 / 0.452 | (基準比較) | — |
| 8A | `eig_vs_pas_gain` | **+0.5153** | +0.544 / +0.483 / +0.519 | `>= +0.35` | PASS |
| 8A | `eig_b1` vs `rand_b1` | 0.9326 vs 0.6681 (**+0.2646**) | +0.281 / +0.221 / +0.292 | `>= +0.12` | PASS |
| **8B IfBranch** | `eig_b2_acc`（`B<=2`） | **0.9576** | 0.967 / 0.946 / 0.960 | `>= 0.85` | PASS |
| 8B | `passive_acc` (`B=0`) | 0.4326 | 0.456 / 0.433 / 0.438 | (基準比較) | — |
| 8B | `eig_b1` vs `rand_b1` | 0.8326 vs 0.6660 (**+0.1667**) | +0.175 / +0.165 / +0.160 | `>= +0.20` | FAIL (-3.33pt) |
| 8B | `eig_ratio`（合成/ランダム EIG比） | **1.896x** | 1.87x / 1.90x / 1.92x | `> 1.50x` | PASS |
| **8C メタ認知** | `certain_stop_rate` (`n_asked=0`) | **0.9667** | 0.950 / 0.967 / 0.983 | `>= 0.95` | PASS |
| 8C | `certain_exact` | **0.9653** | 0.958 / 0.963 / 0.975 | `>= 0.90` | PASS |
| 8C | `contra_reject` (`wasted_asks=0`) | **1.0000** (無駄質問 0) | 1.000 / 1.000 / 1.000 | `>= 0.92` | PASS |
| **8D 日本語 Q&A** | `lang_qa_post_acc` (`pre=0.4427`) | **0.8990** (**+0.4563**) | 0.938 / 0.809 / 0.950 | `>= 0.85` (+0.30) | PASS |
| 8D | `lang_qa_answer_ood` (未見結合) | **0.9778** | 1.000 / 0.933 / 1.000 | `>= 0.90` | PASS |
| 8D | `uncertain_preserve` / `truncation` | **1.0000** / **0** | 1.000 / 1.000 / 1.000 | `trunc == 0` | PASS |
| **維持基準** | Peak VRAM (eval / train) | **0.030 GB** / 0.205 GB | `s42/43/44` 全て 0.030 GB | `< 2.5 GB` | PASS |
| **回帰テスト** | `pytest -q` 単独実行 | **102 passed, 0 failed** | 133.62s (95 既存 + 7 Phase 8) | 全合格 | PASS |

### 8B `B=1` ランダム比差分（+0.1667 vs +0.2000）の診断内訳（`s42`, 60 エピソード）
15 項目の事前ゲート中 **14 項目が余裕をもって合格**し、唯一の未達である `8B_b1_eig_vs_rand_gain = +0.1667` は、`ambig_br` の 3 サブモード間の構造的性質による：
- `mode 0`（`EXISTS` vs `COUNT_GE2`）: `eig_b1 = 0.762` vs `rand_b1 = 0.475` (**`+0.287`**)
- `mode 2`（相関 `EXISTS(c1)` vs `EXISTS(c2)`）: `eig_b1 = 0.838` vs `rand_b1 = 0.600` (**`+0.237`**)
- `mode 1`（`EXISTS` vs `FORALL`）: `eig_b1 = 0.938` vs `rand_b1 = 0.875` (`+0.062`) — ランダム盤面の約 98% が `1 <= count < N` となるため、無作為質問でも 1 手目から 87.5% を当てる上限効果が生じる。データ分布を歪めて見かけ上の `+0.20` を作る操作は行わず、事実をそのまま記録する。

### 検証済み範囲と未検証範囲
- **検証済み**: `rule_id` / `ep_meta` / 正規表現 / 辞書 / 事前学習重みゼロで、明示バージョン空間 `V`・情報利得 EIG による判別実験盤面の離散進化合成・`CERTAIN / CONTRADICTORY` 即時判定（無駄質問 0）・純ニューラル文字 Transformer による OOD 日本語確認応答（`AFFIRM / DENY / UNCERTAIN`）を介した `V` 更新を 3 シードで確認。`outputs/phase8_inquiry_trace.html` にトレース保存済み。
- **未検証**: 自然発話の自由記述チャット全般への汎用対話、実世界ノイズ環境の知覚変換（Phase 10 対象）、n 次元連想記憶空間との統合検索（Phase 9 対象）。
