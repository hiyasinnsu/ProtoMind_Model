# Evaluation Report: `runs/stage4_pm_v6_1`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `2.34535`, KL(KNOWN vs UNKNOWN): `11.3135`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `わからないです。` | CONTRA: `ううん、りんごはあかくないよ。`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。` | UNKNOWN: `そうですね。` | CONTRA: `ううん、メロンはあまくないよ。`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、クジラはさかなじゃないよ。` | UNKNOWN: `うーん、わからないです。` | CONTRA: `うん、クジラはさかなだよ。`
- **そらはあおい？** | KNOWN+: `うん、そらはあおいよ。` | KNOWN-: `ううん、そらはあおくないよ。` | UNKNOWN: `わかんない。` | CONTRA: `ううん、そらはあおくないよ。`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'ごめん、コアラについてはまだ聞いていないからわからないよ。', 'state': 2, 'pol': 0}`
