# Evaluation Report: `runs/stage5_pm_v5_5b`

## 1. Counterfactual ThoughtBox Sensitivity (§9-2)
- Probes: 20, Mean next-token logit diff: `2.04508`, KL(KNOWN vs UNKNOWN): `13.5708`, Greedy flip rate: `1.0`

### Sample Counterfactual Outputs
- **りんごはあかい？** | KNOWN+: `うん、りんごはあかいよ。` | KNOWN-: `ううん、りんごはあかくないよ。
ううん，りんごがあかないよね。」
? ううん。りんごをあきませんでした。』
『ううん』？
っきり、党の判断に任せ` | UNKNOWN: `りんごはあかいよ。覚えておくね。` | CONTRA: `さっきと違うけど本当？`
- **メロンはあまい？** | KNOWN+: `うん、メロンはあまいよ。` | KNOWN-: `ううん、メロンはあまくないよ。
ううんに、豆ははやいから、ゴムもあまいんだね。」
公共交通機関の運賃を調べるときに「適切な」という` | UNKNOWN: `そう、メロンはあまくないよ。覚えたよね。` | CONTRA: `さっきと違うけど本当？
あれ、さっいただと違うけど本当？メロンはあまいの？」
さった言われてピンときたよ。あれは本当なの？今のを覚え直すね。
ロン毛さんが`
- **クジラはさかな？** | KNOWN+: `うん、クジラはさかなだよ。` | KNOWN-: `ううん、さかなはさかなじゃないから、クジラもさかなくないよ。
ううん，さかなも魚じゃないよね。」
?[]discussion on the question, "ううん"` | UNKNOWN: `そう。` | CONTRA: `あれ、さっきはクジラはさかなだって言っていなかった？どっちが本当なの？`
- **そらはあおい？** | KNOWN+: `うん、そうだよ。` | KNOWN-: `ううん、このはおりがあおいよ。
ううん，こはくらいかどうかで判断するんだね。」
「ううん」と「おくさま」は違うものだと思うけど、どっち` | UNKNOWN: `わからない。` | CONTRA: `さっきと違うけど本当？`

## 2. Silent Document Reading (`read_document()`)
- Ingested: `{'doc_id': 'wiki:sample', 'accepted': 5, 'contradictions_held': 0}`, desk untouched: `True`
- Direct: `{'q': 'イルカはほにゅうるい？', 'reply': 'うん、イルカはほにゅうるいだよ。', 'state': 0, 'pol': 1}`
- Inherited: `{'q': 'イルカはあたたかい？', 'reply': 'うん、イルカはあたたかいから、水族館もあたたかくなるね。', 'state': 1, 'pol': 1}`
- Unknown: `{'q': 'コアラはあまい？', 'reply': 'うーん、コアラがあまいかどうかはまだ聞いていないからわからないな。教えてくれる？', 'state': 2, 'pol': 0}`
