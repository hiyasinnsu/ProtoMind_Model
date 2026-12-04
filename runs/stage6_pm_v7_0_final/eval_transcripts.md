# Evaluation Report: `runs/stage6_pm_v7_0_final`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `2.26088`, KL(KNOWN vs UNKNOWN): `11.41607`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `わからないです。` | CONTRA: `うん、りんごはあかいよ。`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。` | UNKNOWN: `そうですね。私はあまいと思うけど、好きな人は好きでしょうか` | CONTRA: `うん、メロンはあまいよ。`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、クジラはさかなじゃないよ。` | UNKNOWN: `うーん、わからないです。` | CONTRA: `うん、クジラはさかなだよ。`
- **そらはあおい？** | KNOWN+: `うん、そらはあおいよ。` | KNOWN-: `ううん、そらはあおくないよ。` | UNKNOWN: `わかんない。` | CONTRA: `うん、そらはあおいよ。`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'memory_layer': 'knowledge', 'accepted': 4, 'contradictions_held': 0, 'causal_edges_added': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'ううん、イルカはあたたかくないよ。', 'state': 1, 'pol': -1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'ごめん、コアラについてはまだ聞いていないからわからないよ。', 'state': 2, 'pol': 0}`
