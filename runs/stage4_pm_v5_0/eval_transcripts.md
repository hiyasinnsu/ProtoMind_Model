# Evaluation Report: `runs/stage4_pm_v5_0`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `0.88455`, KL(KNOWN vs UNKNOWN): `2.19601`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `りんごはあかいよ。` | CONTRA: `うん、りんごはあかいよ。`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。` | UNKNOWN: `メロンはあまいよ。` | CONTRA: `うん、メロンはあまいよ。`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、クジラはさかなだよ。` | UNKNOWN: `さかなだよ。` | CONTRA: `うん、クジラはさかなだよ。`
- **そらはあおい？** | KNOWN+: `うん、そらはあおいよ。` | KNOWN-: `ううん、あのね。すくなくないよ。` | UNKNOWN: `なるほど、そらはあおいよ。` | CONTRA: `うん、あのね。`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはクオーツができる飲食店だよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、コアラがあまいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
