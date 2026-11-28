# Phase 10 設計書：現実の複雑な状況の抽象化（Perception-to-Graph ＋ Top-Down 予測符号化 ＋ `ProtoMindV3` 刷新要否ゲート）

## 1. 全体ロードマップ上の位置づけ（1 → 2 → 3 → 6 → 4 → 5：最終段階）

| Phase | 対応課題 | 主機能 |
|---|---|---|
| Phase 5（完了） | 1. 条件の論理演算 ＋ 関係伝播 | 凍結 `g15` 上に微分可能複合条件木 `CondExpr` と純ニューラル言語統合 |
| Phase 6（完了） | 2. 自発的抽象化（自律チャンク発見・類推） | Wake-Sleep ループでマクロ・複合述語・リレースキーマを教師なしで自発発見 |
| Phase 7（完了） | 3. アルゴリズム的思考（分岐・ループ・計画） | `If/Else` 分岐・`While` 5–8 回長さ外挿・循環安全停止・6–8 手探索・純ニューラル制御言語 |
| Phase 8（完了） | 6. 能動的な確認・実験 | 明示バージョン空間 `V`・EIG 判別盤面合成・`CERTAIN/CONTRADICTORY` 即時判定・純ニューラル日本語 Q&A |
| Phase 9（完了） | 4. 長期記憶の座標空間・距離検索・連想 | $\mathbb{R}^{96}$ 分解座標記憶・$O(N)$ 無教師因果グラフ `W_chain` ＋ 活性拡散・System-2 検算・純ニューラル日本語連想検索 |
| **Phase 10（本フェーズ）** | **5. 現実の複雑な状況の抽象化** | **ノイズ・クラッタ（邪魔物体）・遮蔽・関係偽エッジ・シフトを含む連続観測や冗長雑音入り日本語状況記述を記号グラフ＋$\mathbb{R}^{96}$ へ抽象化し、Top-Down 予測符号化で誤知覚を補正しつつ `ProtoMindV2`＋Phase 5–9 と統合・V3 刷新限界も定量検証** |

## 2. 保護方針・非漏洩原則

以下の既存ファイル・データ・記録は一切変更しない（読み取り・凍結推論のみ）：
- `models/protomind_v2.py`、`env_graph/language.py`、`models/multistep_wm.py`、`models/program_language.py`、`models/compound_cond.py`、`models/compound_language.py`、`models/chunk_memory.py`、`models/algo_program.py`、`models/algo_planner.py`、`models/algo_language.py`、`models/version_space.py`、`models/active_inquiry.py`、`models/inquiry_language.py`、`models/associative_memory.py`、`models/assoc_language.py`
- `data_graph/full/*`、`data_graph/phase4..9/*`
- `F:\GLM_PROJECT\project.md`、`PROTO_MIND/project.md` §9〜§15

推論時非漏洩（Zero-Leakage）と教師位置づけ：
- モデル入力は連続生感覚テンソル `(obs_x, obs_y, rel_x, rel_y, obs_mask)`（最大スロット `M=16`, `D_obj=32`, `D_rel=12`）および冗長雑音入り自然日本語文字列のみ。
- 背景クラッタ識別ビット・欠損マスクビット・正解スロット添字・`rule_id`・スロット名完全一致・正規表現・外部辞書・事前学習済み重みは一切使用・付与しない。
- **教師の使い分け（監査追記）**: 学習時には `SceneAbstractor` が正解記号グラフ (`gt_x_full`, `gt_y_full`, `gt_e_full`, `gt_sal_mask`) を目標として教師あり学習を行っており、10A の数値は教師あり知覚器の変換精度を示す（記号語彙そのものの無教師発見は未検証）。推論時には連続観測のみから記号化を行う。

## 3. アーキテクチャ設計

### 3.1 連続雑音・クラッタ環境物理 `SensorPhysics` (`env_graph/perception_world.py`)
- **`M_MAX_SLOTS = 16`, `D_OBJ = 32`, `D_REL = 12`**:
  - 各属性 `(KIND, STATE, ENERGY, TAG)` には 2 様相プロトタイプ $P_{\text{attr}}[4,4,2,4]$、クラッタには部分的に重なる 8 種背景プロトタイプ $P_{\text{clutter}}[8,16]$ を割り当て、12 次元の時間ドリフト無関係成分（$u_y = 0.6 u_x + 0.8 \epsilon$）と結合後、固定直交混交行列 $Q_{\text{mix}} \in O(28)$ を掛けて意味空間を密に絡ませ、さらに 4 次元連続空間・速度ノイズを加算して `32D` 観測ベクトルを生成する。
  - エッジ観測も $P_{\text{edge}}[5,6]$ と 6 次元近接擬似特徴へ $Q_{\text{edge}} \in O(12)$ を掛けた `12D` 表現に偽エッジ・欠損を混入させる。
  - **真の因果物体（4–8 個）と無関係クラッタ（4–8 個）をランダム置換スロットへ混在**し、クラッタは $x \to y$ で独立に変化するため、単純な差分や背景除去だけでは因果構造を抽出できない。

### 3.2 `SceneAbstractor` ＋ Top-Down 予測符号化 (`models/scene_abstractor.py`)
1. **厳密置換同変 `EdgeAwareRelBlock`**: 位置埋め込みゼロ、ノード＋エッジ双方向更新により `M=16` スロット順列に対して厳密同変。入力に `LayerNorm` を入れ、`gain/bias` OOD シフトへの頑健性を確保。
2. **単一盤面符号化 (`encode_scene`) ＋ 遷移対符号化 (`forward_pair`)**: `[hx, hy, hy - hx]` から孤立・無関係に揺らぐクラッタを排除 (`sal_logits`) し、因果ノードの 4 属性ロジット・5 エッジロジット・顕著性ロジットを推定して `ConceptGraph` 互換 `(8, 4), (8, 8), (8,)` へパックする。
3. **Top-Down System-2 予測符号化 (`induce_and_predict_raw_episode`)**:
   - Bottom-Up だけでは重度遮蔽下（`heavy_occlusion_test`）の MAP 誤読がルール帰納を破壊する。
   - 各セルの事後信頼度 $c = \min(\max p_{sx}, \max p_{sy})$ を用い、高信頼セルの不整合 `mm_high` を厳格に制限（`mm_high > 1` または高信頼 CE `>= tau_contra` で `CONTRADICTORY` 拒否）しつつ、低信頼セルの知覚事後分布 $p_{sy}$ 上の予測符号化期待負対数尤度 $L_{\text{pc}} = -\log \sum_u P_h(y=u \mid \hat{s}_x) p_{sy}(u)$ 最小化＋低信頼入力フリップ検証＋Occam マージン (`0.08`) により真の規則を復元・推論する。

### 3.3 冗長雑音入り日本語状況抽象化 (`env_graph/situation_language.py`, `models/situation_language.py`)
- `SituationLangAbstractor`: ゼロから学習する文字レベル Transformer に **学習可能な顕著性アテンションプーリング** を搭載し、背景ちらつき・照度変化・ノイズ・無関係物体の説明句に囲まれた日本語記述から本質的構造を $\mathbb{R}^{96}$ へ写像。
- 名前一致ゼロ・`<unk>` ゼロ（`train` 文字語彙包含）・切り捨てゼロ（`max_len=128`）で Phase 9 記憶空間を検索し、必要に応じ 1 枚の雑音視覚対で System-2 検算してクラッタ入りクエリ盤面へ適用する。

### 3.4 `ProtoMindV3` 刷新要否判断プローブ (`10D`: `beyond_v2_probe.pt`)
- `ProtoMindV2` が構造的に仮定している **`MAX_ENTITIES = 8`**（例：`N_causal = 10` の完全知覚対切捨て限界）および **4 値離散属性**（例：連続線形拡散 $E_y = 0.5 E_x + 0.5 \overline{E}_{\text{nbr}}$ の量子化誤差下限）を実測し、10A–10C ゲート成否と併せて `v3_trigger_verdict` を客観判定する。

## 4. 事前登録した成功・維持基準（3 シード平均 `s42 / s43 / s44`）
- **10A（連続雑音・クラッタ→グラフ抽象化）**:
  - ID: `id_clutter_f1 >= 0.95`, `id_attr_acc >= 0.95`, `id_edge_acc >= 0.95`
  - OOD 分布シフト＋過密クラッタ (`clutter=7..8, gain/bias shift, spurious_edge=0.18`): `ood_clutter_f1 >= 0.90`, `ood_attr_acc >= 0.90`, `ood_edge_acc >= 0.90`
- **10B（生観測からのエンドツーエンド推論・Phase 5〜9 統合）**:
  - `raw_id_exact >= 0.85`、`raw_ood_exact >= 0.80`（原子＋複合 `AND/OR/NOT/XOR`）
  - `raw_mem_exact >= 0.85`（Phase 9 単一記憶検索）、`raw_chain_exact >= 0.80`（Phase 9 2ホップ活性拡散 `<= 64` ペア）
  - `raw_contra_reject >= 0.90`（矛盾・未登録クエリを安易に「修正」して通さず拒否すること）
  - 重度遮蔽アブレーション: `occ_topdown_exact >= 0.80` **かつ** `occ_topdown_vs_bottomup_gain >= +0.10`（`+10pt` 以上）
- **10C（冗長雑音入り日本語状況抽象化＋クラッタ盤面推論）**:
  - `sit_lang_ood_top5 >= 0.85`、`sit_lang_raw_exact >= 0.85`、`name_match_rate == 0.0`、`truncation_count == 0`、`<unk>` ゼロ
- **10D（V3 診断・合否外参考指標）**: `N=10` 切捨て劣化と連続拡散量子化 MSE を正直に報告し、`v3_trigger_verdict` を出力
- **維持**: Peak VRAM `< 2.5 GB`、全既存 108 テスト＋Phase 10 新規 6 テスト全合格（`114 passed`、`pytest -q` 単独実行）、保護ファイル未変更、簡素最小 HTML 出力。

## 5. タスク一覧
- [x] Task 10-0: 詳細設計書 `docs/designs/phase10_perception_abstraction.md` 作成＋`project.md` §16 骨格登録
- [x] Task 10-1: `env_graph/perception_world.py`・`tests/test_phase10_perception_env.py`・`data_graph/phase10/` 生成
- [x] Task 10-2: `models/scene_abstractor.py`・`train_phase10_abstractor.py`（3 seed）・`tests/test_phase10_abstractor.py`
- [x] Task 10-3: `env_graph/situation_language.py`・`models/situation_language.py`・`train_phase10_lang.py`（3 seed）・`tests/test_phase10_lang.py`
- [x] Task 10-4: `evaluate_phase10_abstraction.py`（3 seed）・`outputs/phase10_perception_abstraction.html`
- [x] Task 10-5: 全 `pytest -q` 単独回帰（`114 passed`）・保護ファイル検証・`project.md` §16 完了記録

## 6. 最終検証結果（3 シード `s42 / s43 / s44`, 2026-11-24）

### 6.1 3シード統合評価表（`runs/p10_abstraction_summary.json`, `ALL_GATES_PASS = True`, 19/19 ゲート合格）

| 区分 | 指標 | 基準 | Seed 42 | Seed 43 | Seed 44 | 3シード平均 | 判定 |
|---|---|---|---|---|---|---|---|
| **10A** | ID `clutter_f1` / `attr_acc` / `edge_acc` | `>= 0.95` | `1.000 / 0.998 / 0.997` | `1.000 / 0.998 / 0.997` | `1.000 / 0.998 / 0.997` | **`1.0000 / 0.9981 / 0.9973`** | PASS |
| **10A** | OOD `clutter_f1` / `attr_acc` / `edge_acc` | `>= 0.90` | `1.000 / 0.996 / 0.993` | `1.000 / 0.996 / 0.993` | `1.000 / 0.996 / 0.993` | **`0.9999 / 0.9961 / 0.9932`** | PASS |
| **10B** | `raw_id_exact` (`id_scene_test`, 120 ep) | `>= 0.85` | `0.9229` | `0.8750` | `0.9229` | **`0.9069`** | PASS |
| **10B** | `raw_ood_exact` (`ood_shift_clutter`, 120 ep) | `>= 0.80` | `0.8167` | `0.8354` | `0.8438` | **`0.8319`** | PASS |
| **10B** | `raw_mem_exact` (`raw_mem_test`, 60 ep) | `>= 0.85` | `0.9333` | `0.9417` | `0.9417` | **`0.9389`** | PASS |
| **10B** | `raw_chain_exact` (`raw_chain_test`, 90 ep, 64ペア) | `>= 0.80` | `0.9111` | `0.8750` | `0.9222` | **`0.9028`** | PASS |
| **10B** | `raw_contra_reject` (`raw_contra_test`, 60 ep) | `>= 0.90` | `0.9333` | `0.9500` | `0.9333` | **`0.9389`** | PASS |
| **10B** | `occ_topdown_exact` vs `occ_bottomup_exact` (100 ep) | `>= 0.80` / gain `>= +0.10` | `0.8275` vs `0.0825` (`+0.7450`) | `0.8575` vs `0.1000` (`+0.7575`) | `0.8200` vs `0.0725` (`+0.7475`) | **`0.8350` vs `0.0850` (`+0.7500`)** | PASS |
| **10C** | `sit_lang_ood_top5` / `sit_lang_raw_exact` | `>= 0.85` / `>= 0.85` | `0.9899 / 0.9595` | `0.9865 / 0.9459` | `1.0000 / 0.9527` | **`0.9921 / 0.9527`** | PASS |
| **10C** | `name_match_rate` / `truncation` / `<unk>` | `0.0` / `0` / `0` | `0.0 / 0 / 0` | `0.0 / 0 / 0` | `0.0 / 0 / 0` | **`0.0 / 0 / 0`** | PASS |
| **維持** | 評価 Peak VRAM | `< 2.5 GB` | `0.067` | `0.067` | `0.067` | **`0.067 GB`** | PASS |

### 6.2 `ProtoMindV3` 構造限界診断（`10D`, 合否外参考指標）
| 診断項目 | 実測値 (3シード平均) | 解釈 |
|---|---|---|
| `n10_native_clutter_f1 / attr_acc / edge_acc` (`N_causal=10, M=16`) | `1.0000 / 0.9981 / 0.9979` | 知覚抽象器 `SceneAbstractor` 自体はスロット数可変であり `N=10` でも高精度に記号化できる |
| `n10_v2_truncated_exact` (`MAX_ENTITIES=8` 制約で評価) | **`0.0000`** | `ProtoMindV2` は構造上最大 8 エンティティまでしか推論できないため `N=10` では必ず 2 個が欠落する |
| `cont_diffusion_quant_mse` ($E_y \in [0, 3]$ 連続拡散の 4 値量子化誤差) | **`0.0808`** | 4 値離散属性を仮定する `V2` では連続ダイナミクスの量子化誤差下限が残る |
| **`v3_trigger.verdict`** | **`EXTEND_V2_SUFFICIENT_FOR_N8_DISCRETE`** | **`N <= 8` かつ 4 値離散関係世界（ロードマップ課題 1〜6 の全範囲）においては凍結 `ProtoMindV2`＋拡張群で全基準を達成しており V3 刷新不要。一方 `N > 8` や連続物理系へ拡張する次期段階が `ProtoMindV3` 刷新トリガー条件となる。** |

### 6.3 全回帰テスト・保護ファイル確認
- `python -X utf8 -m pytest -q`（GPU 単独実行）: **`114 passed, 4 warnings in 281.42s`**（Phase 1〜9 既存 108 件 ＋ Phase 10 新規 6 件、全合格・スキップなし）。
- 保護対象 15 ファイル＋`F:\GLM_PROJECT\project.md`＋`PROTO_MIND/project.md` §9〜§15 のタイムスタンプ・内容未変更を確認済み。
- 可視化レポート: `outputs/phase10_perception_abstraction.html`（最小プレーン HTML + SVG 棒グラフ＋代表トレース＋V3 診断表）。
