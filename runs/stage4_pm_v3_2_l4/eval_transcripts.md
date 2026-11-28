# Evaluation Report: `runs/stage4_pm_v3_2_l4`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.0146`, KL(KNOWN vs UNKNOWN): `0.72149`, Greedy flip rate: `0.9`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかくないよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `ううん、りんごはあかくないよ。` | CONTRA: `ううん、りんごはあかくないよ。`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `うん、メロンはあまいよ。` | UNKNOWN: `うん、メロンはあまいから、メロンもあまいよ。` | CONTRA: `ううん、メロンはあまいから、メロンもあまくないよ。`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `うん、クジラはさかなだよ。` | UNKNOWN: `うん、さかな。` | CONTRA: `ううん、クジラはさかなじゃないから、クジラもさかなじゃないよ。`
- **そらはあおい？** | KNOWN+: `うん、くだものはすずしいよ。` | KNOWN-: `うん、言い間違えた。` | UNKNOWN: `うん、くだものはすずしいから、カンガルーもすずしいよ。` | CONTRA: `ううん、くだものはちいさくないよ。`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、カンガルーはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいから、カンガルーもあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、コアラがあたたかいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
