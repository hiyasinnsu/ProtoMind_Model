# 分析用スクリプト（Phase 2〜3）

判定や分析に使ったスクリプト。プロジェクトのルートから `python -X utf8 analysis/<名前>.py ...` で実行する（各ファイルの冒頭に使い方）。
学習の損失には使わない分析専用のもの（読み取り検査、雑音の位置との照合など）を含む。

- `noise_val_eval.py`: Phase 2.5 の判定用評価（雑音なし・揺らぎ・読み違い、矛盾の検出、雑音位置 AUROC）。環境変数で雑音の判定の切り替えや評価データの差し替えができる。
- `noise_explain.py`: 雑音の判定を言葉で説明できるか（手順 4b）。
- `ambig_question.py`: 曖昧な問題で 2 つの候補を述べて質問できるか（手順 4）。
- `noise_split.py` / `noise_steps.py` / `noise_eval.py`: 雑音がどの段で効くか、検算の回ごとの雑音判定量など。
- `lora_gate.py` / `lora_steps.py`: FastLoRA の受理・拒否と適応の強さの分析。
- `by_cond.py` / `edge_confusion.py` / `probe_edge.py` / `probe_layers.py` / `probe_cond.py` / `error_breakdown.py`: 条件系統別の正答率、つながり条件の誤りの中身、読み取り検査。
- `warm_probe2.py`: 短い学習（ウォームアップ）での比較。
- `tensor_md5.py`: データのテンソル内容の照合。
- `noise_contra_split.py`: 雑音版で雑音判定あり / なしの矛盾の検出を比べ、作り直しを 1 問も採らなかった処理単位を数える（11/22 修正の影響範囲）。
- `noise_twopass_dump.py`: 雑音判定あり / なしの 2 回推論の「矛盾」確率を問題ごとに保存する。
- `noise_pattern_feats.py`: 見逃された矛盾と雑音入りの解ける問題で、雑音の割り当て方（物体数・量）を比べる。
- `contra_tolerant_share.py`: 矛盾のうち「雑音 1 か所で説明できる」ものの割合と、その見逃しを数える（正解を知る全探索）。
- `meta_refit.py`: 雑音版のメタ判断の層だけを、記録した入力で学び直す（Phase 2.5、§9）。
- `split_overlap.py`: 全フェーズのデータで、学習用と評価用の問題の重複を指紋で調べる（§17）。
- `split_rule_disjoint.py`: 保存済みデータで、評価用の新しい組み合わせが学習用に出てこないかをラベルで調べる（§17）。
- `rerun_eval.py`: 評価スクリプトを 1 シードだけ再実行し、記録済みの集計と全項目を比べる（元の集計は控えて復元、§17）。
- `audit_lang_bank_swap.py`: 外部監査提言 #4 — Phase 5・Phase 7 の言語実行を 3 シード（42, 43, 44）で「教師あり `c_bank/a_bank`」「無教師 `proc_c_bank/proc_a_bank`」「バンクなし生連続ベクトル」の 3 条件で比較する（出力: `runs/audit_lang_bank_swap.json`、§18）。
- `audit_p7_planner_ablation.py`: 外部監査提言 #5 — Phase 7 の `AlgorithmicReasoner` を `AlgoPlannerNet` あり（ON）となし（`planner_net=None`, OFF）で 3 シード（42, 43, 44）比較し、正答率・探索呼出数・実行時間を測る（出力: `runs/audit_p7_planner_ablation.json`、§18）。
- `audit_constant_sensitivity.py`: 外部監査提言 #8 — Phase 8・9・10 の推論側主要手動定数（`tau_contra`, `max_hyps`, `pair_budget`, `tau_verify`, `fuzzy_vis_scale`, `temp`, `tau_conf`, `tau_lpc`）を seed 42 で ±20% 周辺で動かし感度を測る（出力: `runs/audit_constant_sensitivity_s42.json`、§18）。
- `benchmark_llm_compare.py`: `ProtoMind`（seed 42, GTX 1660 SUPER）と `opencode-go / deepseek-v4.1-flash` を Phase 5/7/8 の同一問題・同一採点基準で 2 モード（構造化 JSON CoT 88 問＋ネイティブ思考 8k 21 問）直接比較する（出力: `runs/benchmark_llm_deepseek_v41_flash.json`、§19）。
