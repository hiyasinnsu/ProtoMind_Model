# Evaluation Report: `runs/stage4_pm_v5_5d_ft`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.64236`, KL(KNOWN vs UNKNOWN): `14.24164`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `忍耐強いというより、あかいよ。` | CONTRA: `さっきと違うけど本当？`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。` | UNKNOWN: `いいえ、メロンはあまくありません。` | CONTRA: `さっきと違うけど本当？`
- **クジラはさかな？** | KNOWN+: `うん、さかな。` | KNOWN-: `ううん、弦楽器はさかなじゃないから、家電もさかなくないよ。
おさかなは持ち運べる？
ううん，弦楽器がさかなじゃなくて、楽器が持ち運べないんだよね。覚えておくよ！
さあ、カタ` | UNKNOWN: `きりんはさかなくないよ。` | CONTRA: `あれ、覚えておくよ。`
- **そらはあおい？** | KNOWN+: `うん、あおいはあおいよ。` | KNOWN-: `ううん、あおいはあかくないよ。` | UNKNOWN: `あおいよ。覚えたよね。` | CONTRA: `ううん、あしたはあおいよ。`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、コアラがあまいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
