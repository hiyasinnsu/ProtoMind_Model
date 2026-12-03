# Evaluation Report: `runs/stage4_pm_v3_6_l4`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.47769`, KL(KNOWN vs UNKNOWN): `0.94803`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごがあかいかどうかはまだ聞いていないから知らないな。` | KNOWN-: `ううん、りんごはあざわないから、りんごはつめたくないよ。` | UNKNOWN: `そうそう、りんごが甘くて柔らかいから、皮ごと食べられるんだよ。` | CONTRA: `ううん、りんごがあくないよ。`
- **メロンはあまい？** | KNOWN+: `メロンはあまい？` | KNOWN-: `メロンはつめたいから、メロンがつめたいんだよ。` | UNKNOWN: `そうそう、メロンはあまいからメロンがはやいんだよ。` | CONTRA: `ううん、メロンはあまいじゃないよ。`
- **クジラはさかな？** | KNOWN+: `クジラはくろだよ。` | KNOWN-: `ううん、クジラはくろじゃないよ。` | UNKNOWN: `うん、クジラはクジラの仲間で、クジラの餌やりの時間帯に並んでたよ。` | CONTRA: `うん、クジラはすっぱくないよ。`
- **そらはあおい？** | KNOWN+: `うん、綿あめ。` | KNOWN-: `ううん、ピリカがおおきいかどうかはまだ聞いていないから知らないな。` | UNKNOWN: `そうそう、朝の光が当たった瞬間に空気がひんやりしてて、思わず声出ちゃった。` | CONTRA: `うん、ノアがしろいかどうかはまだ聞いていないから知らないな。教えて？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、ほにゅうるい。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、コアラがしろいかどうかはまだ聞いていないから知らないな。教えて？', 'state': 2, 'pol': 0}`
