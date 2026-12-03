# Evaluation Report: `runs/stage4_pm_v3_7_l4`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.4974`, KL(KNOWN vs UNKNOWN): `5.67312`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごがあいよ。` | KNOWN-: `ううん、りんごはあくないよ。` | UNKNOWN: `ごめん、りんごがあかいかどうかはまだ聞いていないからわからないよ。` | CONTRA: `さっきと違うけど本当？`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいから、メロンもあまいよ。` | KNOWN-: `ううん、メロンはあまいから、メロンもあまくないよ。` | UNKNOWN: `ごめん、メロンはあまいかどうかはまだ聞いていないからわからないよ。` | CONTRA: `さっきと違うけど本当？`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、クジラはくろくないから、クジラもみじくないよ。` | UNKNOWN: `うーん、クジラはさかなかどうかはまだ聞いていないからわからないな。教えてくれる？` | CONTRA: `あれ、さっきはクジラはさかなって言っていなかった？どっちが本当なの？`
- **そらはあおい？** | KNOWN+: `うん、覚え直したよ。` | KNOWN-: `ううん、くだものはおおきくないよ。` | UNKNOWN: `ごめん、わからないな。教えてくれる？` | CONTRA: `さっきと違うけど本当？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、魚もはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、コアラがしろいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
