# PROTO_MIND (Phase 1)

非言語2D小世界（5×5グリッド）上で、**狭いワーキングメモリ・再帰的内部検算ループ・複数仮説によるメタ認知・能動的質問**を備える新アーキテクチャ `ProtoMind v1` をゼロから検証するプロジェクト。

## ディレクトリ構成
- `config.py`: 環境・モデル・学習の共通設定
- `env/`: 5×5グリッド環境、構造ルール定義、厳密シンボリックオラクル、データ生成器
- `models/`: 共通エンコーダ、`BaselineTransformer`、`ProtoMindV1`
- `tests/`: 環境・ショートカット監査・モデル・指標の単体テスト
- `train.py`: 学習スクリプト
- `evaluate.py`: ID / Comp-OOD / Rule-OOD / 能動的質問 / 思考ステップ効果の統合評価スクリプト
- `visualize.py`: 思考プロセス可視化（CLI + `outputs/thinking_trace.html`）
- `project.md`: プロジェクト管理・実験台帳

## 主な実行コマンド
```powershell
# 単体テスト
python -X utf8 -m unittest discover -s tests -p "test_env.py" -v
python -X utf8 -m unittest discover -s tests -p "test_models.py" -v

# データ生成
python -X utf8 -m env.generator --out-dir data/full --seed 20261119

# 学習
python -X utf8 train.py --model protomind --seed 42 --data-dir data/full --out-dir runs/protomind_s42
python -X utf8 train.py --model baseline --seed 42 --data-dir data/full --out-dir runs/baseline_s42

# 評価と可視化
python -X utf8 evaluate.py --model protomind --checkpoint runs/protomind_s42/best.pt --data-dir data/full --out runs/protomind_s42/eval.json
python -X utf8 visualize.py --checkpoint runs/protomind_s42/best.pt --data-dir data/full --out outputs/thinking_trace.html
```
