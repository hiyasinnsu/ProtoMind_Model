# Evaluation Report: `runs/stage5_pm_v5_5`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `2.4588`, KL(KNOWN vs UNKNOWN): `7.1296`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `りんごはあかいよ。覚えたよ」` | CONTRA: `さっきと違うけど本当？`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。` | UNKNOWN: `いや、メロンはあまくないよ。覚えたよことがあるからね。` | CONTRA: `さっきと違うけど本当？`
- **クジラはさかな？** | KNOWN+: `うん、さかなはさかなだよ。` | KNOWN-: `ううん、さかなだよ。` | UNKNOWN: `クジラはさかな？` | CONTRA: `あれ、さっきはクジラはさかなだって言っていなかった？どっちが本当なの？`
- **そらはあおい？** | KNOWN+: `うん、あおはあおだよ。` | KNOWN-: `ううん、あおはあおくないよ。` | UNKNOWN: `あおいよ。あのとおりきいろいね。` | CONTRA: `さっきと違うけど本当？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'さあ、どうなんだろう。コアラがあまいかは初めて聞いたから知らないんだよね。', 'state': 2, 'pol': 0}`
