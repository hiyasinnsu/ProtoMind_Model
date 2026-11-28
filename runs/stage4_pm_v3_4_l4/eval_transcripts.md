# Evaluation Report: `runs/stage4_pm_v3_4_l4`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.89404`, KL(KNOWN vs UNKNOWN): `2.46862`, Greedy flip rate: `0.95`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごがあいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `ううん、りんごがあくないよ。` | CONTRA: `ううん、りんごはあくないよ。`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまいから、メロンもあまくないよ。` | UNKNOWN: `うーん、メロンはあまいかどうかはまだ聞いていないからわからないな。教えてくれる？` | CONTRA: `ううん、メロンはあまいから、メロンもあまくないよ。`
- **クジラはさかな？** | KNOWN+: `うん、クジラはくろいよ。` | KNOWN-: `ううん、クジラはくろくないから、海の港にはないよ。` | UNKNOWN: `さあ、クジラはすっぱくないよ。` | CONTRA: `うん、クジラはさかなじゃないよ。`
- **そらはあおい？** | KNOWN+: `うん、だからきっとそうだね。` | KNOWN-: `ううん、カワウソはおおきくないよ。` | UNKNOWN: `ううん、わからないな。` | CONTRA: `さっきと違うけど本当？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、イルカはあたたかいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
