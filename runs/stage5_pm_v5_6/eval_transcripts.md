# Evaluation Report: `runs/stage5_pm_v5_6`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.54053`, KL(KNOWN vs UNKNOWN): `11.11691`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `そうですね。りんごはあかいですが、みかんはあかくないです` | CONTRA: `ううん、りんごはあかいじゃないよ。`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。` | UNKNOWN: `うーん、そうですね。` | CONTRA: `ううん、メロンはあまいよ。`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、クジラはさかなです。` | UNKNOWN: `そうですね。` | CONTRA: `ううん、クジラはさかな？`
- **そらはあおい？** | KNOWN+: `うん、そらはあおいだよ。` | KNOWN-: `ううん、そらはあおくないです。` | UNKNOWN: `そうですね。` | CONTRA: `ううん、そらはあおい？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはさっき聞いた通り、イルカはいい習慣だよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、コアラがあまいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
