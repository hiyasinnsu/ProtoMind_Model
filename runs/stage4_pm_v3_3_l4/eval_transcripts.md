# Evaluation Report: `runs/stage4_pm_v3_3_l4`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.16938`, KL(KNOWN vs UNKNOWN): `1.36007`, Greedy flip rate: `0.8`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごがあかいかどうかはまだ聞いていないから知らないな。教えて？` | KNOWN-: `ううん、りんごがあかいないよ。` | UNKNOWN: `ううん、りんごがあんまり好きじゃないから、リンゴはあくまで甘くてすっぱくないよ。` | CONTRA: `ううん、りんごがあくないよ。`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまい。` | KNOWN-: `ううん、メロンはあまいから、メロンもあまいよ。` | UNKNOWN: `ううん、メロンはすっぱくないよ。` | CONTRA: `うん、メロンはすっぱくないよ。`
- **クジラはさかな？** | KNOWN+: `うん、クジラはくろだよ。` | KNOWN-: `ううん、クジラはくろくないから、クジラもくろくないよ。` | UNKNOWN: `うん、クジラはくろいから、クジラもくろいよ。` | CONTRA: `うん、クジラはくろくないんだね。`
- **そらはあおい？** | KNOWN+: `うん、だからきっとそうだね。` | KNOWN-: `ううん、言い間違えた。` | UNKNOWN: `ううん、コロロがないよ。` | CONTRA: `うん、覚え直したよ。`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、イルカはあたたかいよ。', 'state': 2, 'pol': 0}`
