# Evaluation Report: `runs/stage4_pm_v5_5`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.55132`, KL(KNOWN vs UNKNOWN): `8.34665`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。` | UNKNOWN: `りんごはあかいよ。覚えたよ` | CONTRA: `あれ、さっきはりんごはあかいって言っていなかった？どっちが本当なの？`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。` | UNKNOWN: `メロンはあまいよ。覚えたよね。` | CONTRA: `あれ、さっきはメロンはあまくないって言っていなかった？どっちが本当なの？`
- **クジラはさかな？** | KNOWN+: `うん、わかったよ。` | KNOWN-: `ううん、わからないよ。` | UNKNOWN: `クジラはさかな？` | CONTRA: `あれ、さっきはクジラはさかなだって言っていなかった？どっちが本当なの？`
- **そらはあおい？** | KNOWN+: `うん、あおいよ。` | KNOWN-: `ううん、あおはあおくないよ。` | UNKNOWN: `あおいよ。` | CONTRA: `あれ、さっきはあおいって言っていなかった？どっちが本当なの？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、ほにゅうるいはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいよ。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'さあ、どうなんだろう。コアラがあまいかは初めて聞いたから知らないんだよね。', 'state': 2, 'pol': 0}`
