# Evaluation Report: `runs/stage4_pm_v3_5_l4`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.9899`, KL(KNOWN vs UNKNOWN): `3.63653`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいから、さくらんぼもすずしいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `うーん、りんごが甘くて柔らかいから、あの手が止まらなくなる。` | CONTRA: `さっきと違うけど本当？`
- **メロンはあまい？** | KNOWN+: `うん、メロンがつめたいから、メロンはあまいよ。` | KNOWN-: `ううん、メロンがつめたいから、メロンはあまいんだよ。` | UNKNOWN: `うーん、薄手で開けても中はふわっとで、あの音まで飲みたくなる。` | CONTRA: `さっきと違うけど本当？`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、クジラはさかなじゃないよ。` | UNKNOWN: `うん、あれ、あの水槽の前でずっと立ち止まって見ちゃった。` | CONTRA: `さっきと違うけど本当？`
- **そらはあおい？** | KNOWN+: `うん、きいろくないよ。` | KNOWN-: `ううん、カワウソはキツネはじゃないよ。` | UNKNOWN: `うん、あれ、さっきと違うのかも。` | CONTRA: `さっきと違うけど本当？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいから、ザ順番もおおきいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、イルカがみじかいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
