# Evaluation Report: `runs/stage5_pm_v5_5c`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.89738`, KL(KNOWN vs UNKNOWN): `16.27559`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `忍耐強いというより、忍びの心を表す言葉だよ。` | CONTRA: `さっきと違うけど本当？`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。` | UNKNOWN: `いいえ、メロンはあまいよ。覚えたよね。` | CONTRA: `さっきと違うけど本当？`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、弦楽器はさかなじゃないから、クジラもさかなもないよ。` | UNKNOWN: `いいえ、クジラはさかなです。` | CONTRA: `いいえ、クジラはさかなじゃないよ。`
- **そらはあおい？** | KNOWN+: `うん、やまはあおいよ。` | KNOWN-: `ううん、このあいだはあおくなかったよ。` | UNKNOWN: `わからない。くだものがあるよ。` | CONTRA: `さっきと違うけど本当？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 6, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'さあ、どうなんだろう。コアラがあまいかは初めて聞いたから知らないんだよね。', 'state': 2, 'pol': 0}`
