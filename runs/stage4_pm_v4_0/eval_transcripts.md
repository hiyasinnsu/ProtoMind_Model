# Evaluation Report: `runs/stage4_pm_v4_0`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `1.69558`, KL(KNOWN vs UNKNOWN): `6.37066`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、うん。` | KNOWN-: `ううん、あかいいよ。` | UNKNOWN: `ごめん、りんごについてはまだ聞いていないからわからないよ。` | CONTRA: `ううん、びわはあかくないよ。`
- **メロンはあまい？** | KNOWN+: `うん、うん。` | KNOWN-: `ううん、あのね、` | UNKNOWN: `ごめん、メロンについてはまだ聞いていないからわからないよ。` | CONTRA: `ううん、メロンはあまくないよ。`
- **クジラはさかな？** | KNOWN+: `うん、でも、あのー、なんか、 うん。` | KNOWN-: `ううん、あの、さっきはさかなはみじかくないよ。` | UNKNOWN: `ごめん、クジラについてはまだ聞いていないからわからないよ。` | CONTRA: `ううん、鳥類はさかなじゃないから、クジラもさかなも走らないよ。`
- **そらはあおい？** | KNOWN+: `うん、あのねー。` | KNOWN-: `ううん、あのねー。` | UNKNOWN: `さあ、どうなんだろう。そらがあおいかは初めて聞いたから知らないんだよね。` | CONTRA: `ううん、カワセミはあおいしくないよ。`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、あのね、イルカは折りたためるよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'ごめん、イルカについてはまだ聞いていないからわからないよ。', 'state': 2, 'pol': 0}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'ごめん、コアラについてはまだ聞いていないからわからないよ。', 'state': 2, 'pol': 0}`
